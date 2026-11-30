"""Validated CIFAR inputs and stable sample identities for the experiment runner."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
INDEXED_NAME = re.compile(r"(?:img_)?(\d+)(?:_label_(\d+))?", re.I)
CURRENT_NOISE = re.compile(r"(gaussian|poisson|salt_pepper|speckle)_(\d+\.\d+)")
LEGACY_NOISE = re.compile(r"cifar100(gaussian|poisson|s&p|speckle)(\d+)", re.I)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cifar_class(name):
    return {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[name]


def cifar_transform(checkpoint):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["normalization_mean"], checkpoint["normalization_std"]),
    ])


@dataclass(frozen=True)
class Variant:
    name: str
    source: Path | None

    def metadata(self):
        values = {
            "variant": self.name,
            "dataset_source": "official_cifar" if self.source is None else "generated_images",
            "noise_type": "clean" if self.name in {"clean", "official_clean"} else "other",
            "noise_severity": 0.0 if self.name in {"clean", "official_clean"} else None,
            "noise_parameter": None,
            "noise_parameter_value": None,
        }
        current = CURRENT_NOISE.fullmatch(self.name)
        legacy = LEGACY_NOISE.fullmatch(self.name)
        if not (current or legacy):
            return values
        family, value = (current or legacy).groups()
        family = family.lower().replace("s&p", "salt_pepper")
        if legacy and family == "poisson":
            parameter = "photon_count"
            native = int(value)
            severity = (0.5 / native) ** 0.5
        else:
            parameter = {
                "gaussian": "additive_sigma",
                "poisson": "midgray_preclip_sigma",
                "salt_pepper": "replacement_probability",
                "speckle": "multiplicative_sigma",
            }[family]
            severity = native = float(value) if current else int(value) / 100
        values.update(noise_type=family, noise_severity=severity,
                      noise_parameter=parameter, noise_parameter_value=native)
        return values


def variants_for(root, name, requested):
    root = Path(root)
    candidates = {"official_clean": Variant("official_clean", None)}
    for base in root.iterdir():
        if base.name.lower() != name or not base.is_dir():
            continue
        # A clean set may also be laid out directly in the dataset directory.
        with os.scandir(base) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_dir():
                    slug = path.name
                elif path.suffix.lower() in IMAGE_EXTENSIONS:
                    slug, path = "clean", base
                else:
                    continue
                if slug in candidates and candidates[slug].source != path:
                    raise ValueError(f"Ambiguous {name} variant {slug!r}.")
                candidates[slug] = Variant(slug, path)
    if list(requested) == ["all"]:
        order = [s for s in ("official_clean", "clean") if s in candidates]
        order.extend(sorted(set(candidates) - set(order)))
    else:
        order = ["official_clean" if s == "clean" and "clean" not in candidates else s
                 for s in requested]
    absent = set(order) - candidates.keys()
    if absent:
        raise ValueError(f"Unknown {name} variants: {sorted(absent)}.")
    return [candidates[s] for s in dict.fromkeys(order)]


def listed_images(path, root_variant):
    """List files with fast stat information, preserving class subfolders."""
    with os.scandir(path) as entries:
        for entry in entries:
            candidate = Path(entry.path)
            if entry.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                stat = entry.stat()
                yield candidate, stat.st_size, stat.st_mtime_ns
            elif entry.is_dir() and not root_variant:
                yield from listed_images(candidate, False)


class VariantDataset(Dataset):
    def __init__(self, variant, official, transform, *, limit=None, executor=None):
        self.variant = variant
        self.official = official
        self.transform = transform
        self.executor = executor
        self.paths = None
        labels = np.asarray(official.targets, dtype=np.int64)
        if not len(labels):
            raise ValueError("The official CIFAR test dataset is empty.")
        digest = hashlib.sha256(labels.astype("<i8").tobytes())
        if variant.source is None:
            for filename, md5 in official.test_list:
                digest.update(f"{filename}:{md5}\n".encode())
        else:
            folder = variant.source
            root_variant = folder.name.lower() in {"cifar10", "cifar100"}
            discovered = {}
            for path, size, changed in listed_images(folder, root_variant):
                match = INDEXED_NAME.fullmatch(path.stem)
                if match is None:
                    raise ValueError(f"Expected an official test index in {path}.")
                idx = int(match[1])
                if not 0 <= idx < len(labels) or idx in discovered or size == 0:
                    raise ValueError(f"Invalid, duplicate, or empty CIFAR image at {path}.")
                if match[2] is not None and int(match[2]) != labels[idx]:
                    raise ValueError(f"Embedded label disagrees with the official label at {path}.")
                if path.parent != folder and path.parent.name in official.class_to_idx:
                    if official.class_to_idx[path.parent.name] != labels[idx]:
                        raise ValueError(f"Class folder disagrees with the official label at {path}.")
                discovered[idx] = (path, size, changed)
            if len(discovered) != len(labels):
                raise ValueError(f"{folder}: found {len(discovered)} of {len(labels)} CIFAR indices.")
            self.paths = []
            for idx in range(len(labels)):
                path, size, changed = discovered[idx]
                self.paths.append(path)
                digest.update(f"{idx}:{path.relative_to(folder).as_posix()}:{size}:{changed}\n".encode())
        self.labels = labels[:limit].copy()
        self.identity = digest.hexdigest()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        if self.paths is None:
            sample, _ = self.official[index]
            sample = self.transform(sample)
        else:
            with Image.open(self.paths[index]) as raw:
                if raw.size != (32, 32):
                    raise ValueError(f"Expected a 32x32 CIFAR image at {self.paths[index]}.")
                pixels = np.array(raw.convert("RGB"))
            sample = self.transform(pixels)
        return sample, int(self.labels[index]), index

    def __getitems__(self, indices):
        if self.executor is None:
            return [self[index] for index in indices]
        return list(self.executor.map(self.__getitem__, indices))


class SplitDataset(Dataset):
    def __init__(self, official_train, indices):
        self.official_train = official_train
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample_id = self.indices[index]
        image, label = self.official_train[sample_id]
        return image, label, sample_id


def checked_splits(checkpoint, size):
    train = checkpoint["train_indices"]
    validation = checkpoint["validation_indices"]
    if set(train).intersection(validation) or sorted([*train, *validation]) != list(range(size)):
        raise ValueError("The saved train and validation indices do not partition CIFAR training data.")
    return train, validation

