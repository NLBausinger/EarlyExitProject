"""Atomic per-variant records and reusable experiment metadata."""
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


SCHEMA_VERSION = 1


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, write, *, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value, *, readable=False):
    if readable:
        atomic_write(path, lambda stream: json.dump(value, stream, indent=2, allow_nan=False))
        return
    atomic_write(path, lambda stream: stream.write(json_text(value) + "\n"))


@contextmanager
def directory_lock(path):
    """The OS releases the lock when a runner exits or is interrupted."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another process is using {path}.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another process is using {path}.") from exc
        yield


class RunRecords:
    def __init__(self, path, metadata, *, named_conditions=False):
        self.path = path
        self.named_conditions = named_conditions
        manifest = path / "manifest.json"
        if not manifest.exists():
            write_json(manifest, metadata, readable=named_conditions)
        else:
            existing = json.loads(manifest.read_text(encoding="utf-8"))
            if digest(existing["specification"]) != digest(metadata["specification"]):
                raise ValueError(f"Output directory belongs to a different experiment: {path}")

    def record_paths(self, dataset, variant):
        if self.named_conditions:
            if Path(variant).name != variant or variant in {"", ".", "..", "manifest"}:
                raise ValueError(f"Invalid condition filename: {variant!r}")
            return self.path / f"{variant}.json", self.path / "predictions" / f"{variant}.npz"
        key = digest([dataset, variant])[:24]
        stem = f"{dataset}_{key}"
        return (self.path / "variants" / f"{stem}.json",
                self.path / "variants" / f"{stem}.npz")

    def completed(self, dataset, variant, input_identity):
        metadata, arrays = self.record_paths(dataset, variant)
        if not metadata.exists():
            return False
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record["input_identity"] != input_identity:
            raise ValueError(
                f"Input files changed after evaluating {dataset}/{variant}. "
                "Choose a new output directory so the original results are preserved."
            )
        return (arrays.is_file() and arrays.stat().st_size == record["arrays_bytes"]
                and file_digest(arrays) == record["arrays_sha256"])

    def commit(self, dataset, variant, input_identity, rows, arrays, extra=None):
        metadata, image_output = self.record_paths(dataset, variant)
        atomic_write(image_output, lambda stream: np.savez_compressed(stream, **arrays), binary=True)
        write_json(metadata, {
            "dataset": dataset,
            "variant": variant,
            "input_identity": input_identity,
            "arrays": image_output.relative_to(metadata.parent).as_posix(),
            "arrays_bytes": image_output.stat().st_size,
            "arrays_sha256": file_digest(image_output),
            "rows": rows,
            "details": extra or {},
        }, readable=self.named_conditions)

    def export_summary(self):
        rows = []
        directory = self.path if self.named_conditions else self.path / "variants"
        for path in sorted(directory.glob("*.json")):
            if path.name == "manifest.json":
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            arrays = path.parent / record["arrays"]
            if arrays.is_file() and arrays.stat().st_size == record["arrays_bytes"]:
                rows.extend(record["rows"])
        if not rows:
            return
        rows.sort(key=lambda row: (
            row["dataset"], row["noise_type"] != "clean", row["noise_type"],
            row["noise_severity"] if row["noise_severity"] is not None else -1,
            row["variant"], row["strategy"], row["strategy_hyperparameters"],
        ))
        fields = list(dict.fromkeys(k for row in rows for k in row))

        def write(stream):
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)

        atomic_write(self.path / "summary.csv", write)

