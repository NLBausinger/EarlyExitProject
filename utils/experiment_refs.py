"""Training-only reference inputs and one-forward batch collection."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.exit_references import fit_e2cm, fit_nn
from utils.experiment_data import SplitDataset, checked_splits, cifar_class, cifar_transform
from utils.experiment_state import digest, directory_lock, write_json


@dataclass
class Batch:
    labels: np.ndarray
    ids: np.ndarray
    final: np.ndarray
    choices: np.ndarray
    confidence: np.ndarray
    logits: np.ndarray | None
    features: tuple | None


def collect_batch(model, device, data, *, want_features, want_logits):
    images, labels, ids = data
    images = images.to(device)
    with torch.no_grad():
        if want_features:
            final, exits, pooled = model.forward_with_features(images, return_exits=True)
            vectors = [pooled[key] for key in model.exit_ids]
            widths = np.cumsum([vector.shape[1] for vector in vectors[:-1]])
            features = tuple(np.split(torch.cat(vectors, dim=1).cpu().numpy(), widths, axis=1))
        else:
            final, exits = model(images, return_exits=True)
            features = None
        final_predictions = final.argmax(dim=-1).cpu().numpy()
        return observations(model, labels.numpy(), ids.numpy(), final_predictions,
                            exits, features, want_logits)


def observations(model, labels, ids, final, exits, features, want_logits):
    logits = torch.stack([exits[key] for key in model.exit_ids], dim=1)
    confidence, choices = logits.softmax(dim=-1).max(dim=-1)
    return Batch(labels, ids, final, choices.cpu().numpy(), confidence.cpu().numpy(),
                 logits.cpu().numpy() if want_logits else None, features)


def replay_pooled(model, device, flat, widths, labels, ids, final, *, want_features, want_logits):
    with torch.no_grad():
        pooled = torch.from_numpy(flat).to(device)
        exits = {
            key: model.exit_heads[key].classifier(features)
            for key, features in zip(model.exit_ids, pooled.split(widths, dim=1))
        }
        features = tuple(np.split(flat, np.cumsum(widths[:-1]), axis=1)) if want_features else None
        return observations(model, labels, ids, final, exits, features, want_logits)


def frozen_backbone_identity(checkpoint):
    fingerprint = hashlib.sha256()
    for name, tensor in sorted(checkpoint["model_state_dict"].items()):
        if not name.startswith("exit_heads."):
            value = tensor.detach().cpu().contiguous().numpy()
            fingerprint.update(f"{name}:{value.dtype}:{value.shape}\n".encode())
            fingerprint.update(value.tobytes())
    return fingerprint.hexdigest()


def training_data(name, data_root, checkpoint):
    official = cifar_class(name)(
        root=str(data_root), train=True, download=False, transform=cifar_transform(checkpoint),
    )
    if list(official.classes) != checkpoint["class_names"]:
        raise ValueError(f"Checkpoint classes disagree with official {name} training classes.")
    train, validation = checked_splits(checkpoint, len(official))
    return official, train, validation


def reference_inputs(cache_root, model, device, checkpoint, checkpoint_hash, official, train,
                     *, want_features, want_logits, batch_size, workers, implementation):
    if not (want_features or want_logits):
        return None, None, None
    common = {
        "dataset": checkpoint["dataset"],
        "training_files": official.train_list,
        "train_indices_digest": digest(train),
        "exit_ids": list(model.exit_ids),
        "normalization": [checkpoint["normalization_mean"], checkpoint["normalization_std"]],
        "pooling": checkpoint["config"]["RESNET_TRAINING_POOLING_MODE"],
        "device": str(device),
        "implementation": implementation,
    }
    specifications = {}
    if want_features:
        specifications["features"] = dict(common, representation="pooled_backbone",
                                          weights=frozen_backbone_identity(checkpoint))
    if want_logits:
        specifications["logits"] = dict(common, representation="pre_softmax_head_logits",
                                        weights=checkpoint_hash)
    paths = {kind: cache_root / f"{kind}_{digest(spec)[:24]}_v1"
             for kind, spec in specifications.items()}
    with directory_lock(cache_root):
        missing = set()
        for kind, entry in paths.items():
            if not (entry / "complete.json").is_file():
                missing.add(kind)
                entry.mkdir(parents=True, exist_ok=True)
        if missing:
            loader = DataLoader(SplitDataset(official, train), batch_size=batch_size,
                                shuffle=False, num_workers=workers)
            start = 0
            arrays = {}
            for data in loader:
                batch = collect_batch(model, device, data, want_features="features" in missing,
                                      want_logits="logits" in missing)
                stop = start + len(batch.ids)
                if not np.array_equal(batch.ids, train[start:stop]):
                    raise ValueError("Reference loader changed the stored training-index order.")
                if batch.features is not None:
                    matrices = batch.features
                else:
                    matrices = None
                if start == 0:
                    if matrices is not None:
                        widths = [matrix.shape[1] for matrix in matrices]
                        arrays["features"] = np.lib.format.open_memmap(
                            paths["features"] / "data.npy", mode="w+", dtype=np.float32,
                            shape=(len(train), sum(widths)),
                        )
                    if batch.logits is not None:
                        arrays["logits"] = np.lib.format.open_memmap(
                            paths["logits"] / "data.npy", mode="w+", dtype=np.float32,
                            shape=(len(train), *batch.logits.shape[1:]),
                        )
                if matrices is not None:
                    arrays["features"][start:stop] = np.concatenate(matrices, axis=1)
                if batch.logits is not None:
                    arrays["logits"][start:stop] = batch.logits
                if start == 0 or stop == len(train) or stop // 10000 > start // 10000:
                    print(f"  Reference inference {stop}/{len(train)}", flush=True)
                start = stop
            if start != len(train):
                raise RuntimeError("Reference inference returned an incomplete training split.")
            for kind, saved in arrays.items():
                saved.flush()
                details = {"specification": specifications[kind], "shape": list(saved.shape)}
                if kind == "features":
                    details["widths"] = widths
                write_json(paths[kind] / "complete.json", details)
        results = {}
        for kind, entry in paths.items():
            metadata = json.loads((entry / "complete.json").read_text(encoding="utf-8"))
            if digest(metadata["specification"]) != digest(specifications[kind]):
                raise ValueError(f"Reference cache specification mismatch at {entry}.")
            matrix = np.load(entry / "data.npy", mmap_mode="r", allow_pickle=False)
            if list(matrix.shape) != metadata["shape"] or matrix.dtype != np.float32:
                raise ValueError(f"Reference cache shape or type mismatch at {entry}.")
            results[kind] = tuple(np.split(matrix, np.cumsum(metadata["widths"][:-1]), axis=1)) \
                if kind == "features" else matrix
    labels = np.asarray(official.targets, dtype=np.int64)[train]
    return results.get("features"), results.get("logits"), labels


def fit_references(features, logits, labels, num_classes):
    e2cm = fit_e2cm(features, labels, num_classes) if features is not None else None
    nearest = fit_nn(logits) if logits is not None else None
    return e2cm, nearest

