"""Evaluate CIFAR early-exit policies with resumable per-variant results.

Run from repository root:
    python -m utils.eval_strategies --device cpu

Only checkpoints identifying *trained* exit heads are accepted by default.
Use --allow-untrained-heads for diagnostic experiments, never for final results.
"""
from __future__ import annotations

import argparse
import re
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
LABEL_PATTERN = re.compile(r"(?:^|[_-])label[_-]?(\d+)(?:[_-]|$)", re.I)
DEFAULTS = {
    "RESNET_EVAL_CONFIDENCE_THRESHOLDS": [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99],
    "RESNET_EVAL_PATIENCE_VALUES": [2, 3, 4, 5, 6, 8, 10],
    "RESNET_EVAL_STRATEGIES": ["confidence", "patience"],
    "RESNET_EVAL_NOISE_DATASETS": ["all"],
    "RESNET_EVAL_FINAL_FALLBACK": True,
    "RESNET_EVAL_BATCH_SIZE": 128,
    "RESNET_EVAL_WORKERS": 0,
}


def indexed_cifar_targets(data_root, dataset_name):
    """Original CIFAR test labels, whose standard sequence contains 10,000 images."""
    dataset_class = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    try:
        dataset = dataset_class(root=str(data_root), train=False, download=False)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Original {dataset_name} test labels are missing under {data_root}. "
            "Run: python -m utils.download_datasets"
        ) from exc
    return dataset


def check_indexed_clean(paths, cifar_test):
    """Check numbered test-set coverage without comparing image pixel content.

    Labels are assigned by numeric filename index, assuming original CIFAR test
    ordering is preserved. This does NOT independently validate that assumption.
    """
    expected = set(range(len(cifar_test)))
    actual = [int(p.stem) for p in paths if p.stem.isdecimal()]
    if len(paths) != len(expected) or len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(
            "Numbered clean images must cover CIFAR test indices 00000 through 09999 "
            "exactly, with no missing or duplicate indices."
        )


class LabeledImages(Dataset):
    """Read generated images; filename 'img_00001_label_12.png' preserves label."""

    def __init__(self, paths, transform, class_names, cifar_test=None):
        self.items = []
        class_lookup = {name: i for i, name in enumerate(class_names)}
        for path in paths:
            match = LABEL_PATTERN.search(path.stem)
            if match:
                label = int(match.group(1))
            elif path.parent.name in class_lookup:
                label = class_lookup[path.parent.name]
            elif cifar_test is not None and path.stem.isdecimal():
                index = int(path.stem)
                if not 0 <= index < len(cifar_test.targets):
                    raise ValueError(f"CIFAR test index out of range: {path}")
                label = int(cifar_test.targets[index])
            else:
                raise ValueError(
                    f"No label in {path}. Expected '*_label_N.png' or a class-named folder."
                )
            if not 0 <= label < len(class_names):
                raise ValueError(f"Invalid label {label} in {path}")
            self.items.append((path, label))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            sample = self.transform(image.convert("RGB"))
        return sample, label


def dataset_variants(data_root, dataset_name, requested):
    """Identify image-containing variants underneath data/<dataset_name>."""
    base = data_root / dataset_name
    if not base.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {base}")
    by_variant = defaultdict(list)
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        relative_parent = path.parent.relative_to(base)
        # Flat variants: clean/img...png, gaussian_0.05/img...png
        # Class folders: clean/cat/foo.png -> clean (class name is label).
        parent_parts = relative_parent.parts
        variant = parent_parts[0] if parent_parts else "clean"
        by_variant[variant].append(path)
    if not by_variant:
        raise FileNotFoundError(f"No labeled images found beneath {base}")
    if requested != ["all"]:
        unknown = sorted(set(requested) - set(by_variant))
        if unknown:
            raise ValueError(f"Missing variants in {base}: {unknown}")
        by_variant = {name: by_variant[name] for name in requested}
    return dict(sorted(by_variant.items()))


def choose_checkpoint(checkpoint_dir, dataset_name, override=None, allow_untrained=False,
                      *, architecture=None):
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = []
    for path in checkpoint_dir.glob("*.pt"):
        # Metadata, not filename, determines dataset and best validation score.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if str(checkpoint.get("dataset", "")).lower() != dataset_name:
            continue
        trained = checkpoint.get("exit_heads_trained") is True
        if not allow_untrained and not trained:
            continue
        if architecture is not None and checkpoint.get("exit_head_architecture", "linear") != architecture:
            continue
        score = checkpoint.get("best_validation_accuracy")
        if score is None or not np.isfinite(float(score)):
            continue
        candidates.append((-int(trained), -float(score), path.name, path))
    if not candidates:
        raise FileNotFoundError(
            f"No eligible scored {dataset_name} checkpoints in {checkpoint_dir}. "
            "Trained exit heads are required unless --allow-untrained-heads is set."
        )
    return min(candidates)[-1]


def settings(path):
    data = dict(DEFAULTS)
    if path.is_file():
        data.update({k: v for k, v in runpy.run_path(str(path)).items() if k.startswith("RESNET_EVAL_")})
    thresholds = data["RESNET_EVAL_CONFIDENCE_THRESHOLDS"]
    patience = data["RESNET_EVAL_PATIENCE_VALUES"]
    if not isinstance(thresholds, (tuple, list)) or any(
        isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t) or not 0 < t <= 1
        for t in thresholds
    ):
        raise ValueError("Confidence thresholds must be a list of probabilities in (0,1].")
    if not isinstance(patience, (tuple, list)) or any(
        isinstance(p, bool) or not isinstance(p, int) or p < 2 or p > 82 for p in patience
    ):
        raise ValueError("Patience values must be integers from 2 to 82.")
    if not data["RESNET_EVAL_FINAL_FALLBACK"]:
        raise ValueError("A final-classifier fallback is required.")
    if not set(data["RESNET_EVAL_STRATEGIES"]).issubset({"confidence", "patience"}):
        raise ValueError("Supported strategies: confidence, patience")
    if not isinstance(data["RESNET_EVAL_NOISE_DATASETS"], (tuple, list)):
        raise ValueError("RESNET_EVAL_NOISE_DATASETS must be a list")
    return data


def prediction_matrix(model, loader, device):
    """Single full forward per batch; ordered heads are reused for every parameter."""
    exit_ids = list(model.exit_ids)
    labels, choices, confidences, final_choices = [], [], [], []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            final, exits = model(images, return_exits=True)
            logits = torch.stack([exits[key] for key in exit_ids], dim=1)
            # Confidence is maximum softmax probability; shapes [batch, exits].
            probs = logits.softmax(dim=-1)
            conf, choice = probs.max(dim=-1)
            labels.append(targets.numpy())
            choices.append(choice.cpu().numpy())
            confidences.append(conf.cpu().numpy())
            final_choices.append(final.argmax(dim=-1).cpu().numpy())
    return (
        np.concatenate(labels), np.concatenate(choices),
        np.concatenate(confidences), np.concatenate(final_choices), exit_ids
    )


def early_decisions(choices, confidences, strategy, parameter):
    """Return earliest successful head for each image, or -1 for fallback."""
    from utils.early_exit_strategies import Policy, select_exits

    if strategy == "confidence":
        policy = Policy(strategy, threshold=parameter)
    elif strategy == "patience":
        policy = Policy(strategy, patience=parameter)
    else:
        raise ValueError(strategy)
    selected = select_exits(policy, choices, confidences)
    return np.where(selected == choices.shape[1], -1, selected).astype(np.int32)


def report_row(dataset_name, variant, path, score, heads_trained, strategy, param,
               labels, choices, confidences, final_choices, exit_ids):
    selected = early_decisions(choices, confidences, strategy, param)
    early = selected >= 0
    prediction = final_choices.copy()
    indices = np.flatnonzero(early)
    prediction[indices] = choices[indices, selected[indices]]
    total = len(labels)
    correct = prediction == labels
    final_accuracy = np.mean(final_choices == labels)
    mean_depth = np.mean(np.where(early, selected + 1, len(exit_ids) + 1))
    return {
        "dataset": dataset_name, "variant": variant, "checkpoint": path.name,
        "validation_accuracy": f"{score:.6f}", "exit_heads_trained": heads_trained,
        "strategy": strategy, "parameter": param, "samples": total,
        "accuracy": f"{correct.mean():.6f}",
        "final_classifier_accuracy": f"{final_accuracy:.6f}",
        "early_exit_rate": f"{early.mean():.6f}",
        "final_fallback_rate": f"{(~early).mean():.6f}",
        "mean_exit_index_1based": f"{mean_depth:.4f}",
        "early_exit_accuracy": f"{correct[early].mean():.6f}" if early.any() else "",
        "early_exit_count": int(early.sum()),
        "final_fallback_count": int((~early).sum()),
    }, selected, prediction


def run(args):
    from utils.early_exit_experiment import run as execute
    return execute(args, DEFAULTS, choose_checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("config/config.txt"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluations/early_exit_runs"))
    parser.add_argument("--run-name", default="experiment")
    parser.add_argument("--cifar10-checkpoint", type=Path)
    parser.add_argument("--cifar100-checkpoint", type=Path)
    parser.add_argument("--architecture", choices=("linear", "mlp"))
    parser.add_argument("--datasets", "--dataset", nargs="+", choices=("cifar10", "cifar100"),
                        default=("cifar10", "cifar100"))
    parser.add_argument("--variants", "--variant", nargs="+")
    parser.add_argument("--cifar10-variants", nargs="+")
    parser.add_argument("--cifar100-variants", nargs="+")
    parser.add_argument("--strategies", nargs="+",
                        choices=("all", "confidence", "patience", "e2cm", "nearest_neighbor"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "directml"), default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--image-readers", type=int, default=16,
                        help="Parallel PNG decoders when DataLoader workers is zero")
    parser.add_argument("--nn-backend", choices=("cpu", "torch_cpu", "device"), default="cpu",
                        help="Exact NumPy search or certified Torch shortlisting with CPU fallback")
    parser.add_argument("--nn-query-chunk", type=int, default=128)
    parser.add_argument("--nn-reference-chunk", type=int, default=49152)
    parser.add_argument("--limit", type=int, help="First N official test indices for a pilot")
    parser.add_argument("--cache-eval-features", action="store_true",
                        help="Reuse pooled frozen-backbone inputs across head architectures and sweeps")
    parser.add_argument("--calibrate", action="store_true",
                        help="Mark an operating point per policy using the held-out validation split")
    parser.add_argument("--validation-accuracy-ratio", type=float, default=0.95)
    parser.add_argument("--allow-untrained-heads", action="store_true")
    parser.add_argument("--per-image", action="store_true",
                        help="Compatibility flag. Compact per-image records are always saved.")
    args = parser.parse_args()
    if args.per_image:
        print("Per-image records will be saved in the variant NPZ files.", flush=True)
    return run(args)


if __name__ == "__main__":
    main()
