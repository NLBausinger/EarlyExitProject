import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.resnet56 import ALL_EXIT_IDS, ARCHITECTURE_SETTINGS, ResNet56
from utils.cifar_paths import cifar_root


def choose_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "directml":
        try:
            import torch_directml
        except ImportError as exc:
            raise RuntimeError(
                "DirectML requested but torch-directml is not installed."
            ) from exc
        return torch_directml.device(), "directml"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return torch.device(requested), requested


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint with model and configuration fields.")

    # Epoch snapshots contain just the two heads. Recover their exact frozen backbone.
    snapshot = None
    if checkpoint.get("format") == "resnet56_exit_heads_v1":
        snapshot = checkpoint
        backbone_path = Path(checkpoint_path).parent / snapshot["base_checkpoint"]
        if hashlib.sha256(backbone_path.read_bytes()).hexdigest() != snapshot["base_sha256"]:
            raise ValueError(f"Backbone checksum mismatch for {backbone_path}")
        checkpoint = torch.load(backbone_path, map_location="cpu", weights_only=True)

    required = {
        "model_state_dict",
        "config",
        "dataset",
        "normalization_mean",
        "normalization_std",
    }
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(
            f"Checkpoint is missing fields: {sorted(missing)}"
        )

    config = checkpoint["config"]
    dataset_name = checkpoint["dataset"].lower()
    if dataset_name not in ("cifar10", "cifar100"):
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    for key, expected in ARCHITECTURE_SETTINGS.items():
        if key not in config or config[key] != expected:
            raise ValueError(
                f"{key} must be {expected!r} for this implementation; "
                f"checkpoint contains {config.get(key)!r}."
            )

    num_classes = 10 if dataset_name == "cifar10" else 100
    architecture = checkpoint.get("exit_head_architecture", "linear")
    if architecture == "mlp" and "exit_head_hidden_multiplier" not in checkpoint:
        raise ValueError("MLP checkpoint is missing its exit head hidden multiplier.")
    model = ResNet56(
        num_classes=num_classes,
        pooling_mode=config["RESNET_TRAINING_POOLING_MODE"],
        exit_ids=checkpoint.get("exit_ids", ALL_EXIT_IDS),
        exit_head_architecture=architecture,
        exit_head_hidden_multiplier=checkpoint.get("exit_head_hidden_multiplier", 1.0),
    )
    if "exit_ids" in checkpoint:
        saved_exit_ids = checkpoint["exit_ids"]
        if not isinstance(saved_exit_ids, (list, tuple)) or list(saved_exit_ids) != model.exit_ids:
            raise ValueError("Checkpoint exit order does not match the model.")
    elif architecture == "mlp":
        raise ValueError("MLP checkpoint is missing its exit order.")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if snapshot is not None:
        layout = snapshot.get("exit_head_architecture", architecture)
        if layout == "linear-mlp" and layout != architecture:
            model.set_second_exit_mlp()
        elif layout != architecture:
            raise ValueError(f"Unsupported snapshot architecture: {layout}")
        for name, state in snapshot["exit_heads"].items():
            model.exit_heads[name].load_state_dict(state, strict=True)
        checkpoint.update(
            model_state_dict=model.state_dict(), exit_heads_trained=True,
            exit_head_architecture=model.exit_head_architecture,
            trained_exit_ids=list(snapshot["exit_heads"]), exit_head_epoch=snapshot["epoch"],
            model_name=Path(checkpoint_path).stem,
        )
    model.to(device).eval()

    mean = np.asarray(checkpoint["normalization_mean"], dtype=float)
    std = np.asarray(checkpoint["normalization_std"], dtype=float)
    if (
        mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Expected three finite means and positive stds.")

    return model, checkpoint, dataset_name, num_classes


def evaluate(model, loader, device):
    targets = []
    predictions = []
    total_loss = 0.0
    total_samples = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)  # Final classifier only.
            if not torch.isfinite(logits).all():
                raise ValueError("Model produced nonfinite logits.")

            total_loss += criterion(logits, labels).item()
            total_samples += labels.size(0)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    if total_samples == 0:
        raise ValueError("Test dataset is empty.")

    return (
        np.asarray(targets),
        np.asarray(predictions),
        total_loss / total_samples,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, help="Report directory. Defaults to metrics/ beside the checkpoint.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "directml"), default="auto"
    )
    args = parser.parse_args()

    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive; workers nonnegative.")

    device, _ = choose_device(args.device)

    model, checkpoint, dataset_name, num_classes = load_model(
        args.model, device
    )
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            checkpoint["normalization_mean"],
            checkpoint["normalization_std"],
        ),
    ])
    dataset_class = (
        datasets.CIFAR10 if dataset_name == "cifar10"
        else datasets.CIFAR100
    )
    test_set = dataset_class(
        root=str(cifar_root(args.data_root, dataset_name)),
        train=False,
        download=args.download,
        transform=transform,
    )

    class_names = list(test_set.classes)
    saved_names = checkpoint.get("class_names")
    if saved_names is not None and list(saved_names) != class_names:
        raise ValueError(
            "Checkpoint class ordering differs from test dataset."
        )

    loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    y_true, y_pred, cross_entropy = evaluate(model, loader, device)

    labels = list(range(num_classes))
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_class = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=6,
        zero_division=0,
    )
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts,
        row_totals,
        out=np.zeros_like(counts, dtype=float),
        where=row_totals != 0,
    )

    model_name = str(
        checkpoint.get("model_name") or args.model.stem
    )
    if model_name in (".", "..") or any(
        char in model_name for char in '<>:"/\\|?*\n\r'
    ):
        raise ValueError("model_name must be a filename-safe name.")

    report = [
        f"Model: {model_name}",
        f"Checkpoint: {args.model.resolve()}",
        f"Dataset: {dataset_name}",
        "Split: official clean test set",
        "Classifier: final",
        f"Test samples: {len(y_true)}",
        f"Device: {device}",
        f"Top-1 accuracy: {accuracy:.6f} ({accuracy * 100:.2f}%)",
        f"Macro F1: {macro_f1:.6f}",
        f"Cross-entropy loss: {cross_entropy:.6f}",
        "",
        "Configuration:",
        json.dumps(checkpoint["config"], indent=2),
        "",
        "Normalization mean:",
        json.dumps(checkpoint["normalization_mean"]),
        "Normalization std:",
        json.dumps(checkpoint["normalization_std"]),
        "",
        "Per-class report:",
        per_class,
        "Confusion matrix labels, in row/column order:",
        json.dumps(class_names),
        "Rows = true classes; columns = predicted classes.",
        "",
        "Confusion matrix — counts:",
        np.array2string(counts, threshold=np.inf, max_line_width=240),
        "",
        "Confusion matrix — row-normalized proportions:",
        np.array2string(
            normalized, precision=6, threshold=np.inf,
            max_line_width=240,
        ),
    ]

    history = checkpoint.get("training_history")
    if history is not None:
        report.extend([
            "",
            "Training/validation history:",
            json.dumps(history, indent=2),
        ])
    else:
        report.extend([
            "",
            "Training/validation history not included in checkpoint.",
        ])

    output_dir = args.output_dir or args.model.parent / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}_eval.txt"
    output_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Top-1 accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.6f}")
    print(f"Cross-entropy: {cross_entropy:.6f}")
    print(f"Report saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()