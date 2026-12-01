"""Train the configured intermediate classifiers of a frozen CIFAR ResNet-56.

Run from the repository root:
    python -m utils.train_exit_heads --model checkpoints/NAME.pt --device directml --architecture mlp

The original checkpoint is preserved. Pooled features from the frozen backbone
are collected once per clean split. Optimization and model selection use the
checkpoint's original training/validation indices. The official clean test set
is used only for the final exit-accuracy report.
"""

import argparse
import csv
import json
import random
import runpy
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from models.resnet56 import DEFAULT_CONFIG, ResNet56, seed_worker
from utils.cifar_paths import cifar_root
from utils.eval_model import choose_device, load_model


def initialize_exit_heads(source_model, source, architecture, hidden_multiplier):
    model = ResNet56(
        source_model.final_head.classifier.out_features,
        pooling_mode=source["config"]["RESNET_TRAINING_POOLING_MODE"],
        exit_ids=source_model.exit_ids,
        exit_head_architecture=architecture,
        exit_head_hidden_multiplier=hidden_multiplier,
    )
    source_state = source["model_state_dict"]
    if architecture == "linear" and source_model.exit_head_architecture == "linear":
        model.load_state_dict(source_state, strict=True)
    else:
        state = model.state_dict()
        state.update({
            name: tensor
            for name, tensor in source_state.items()
            if not name.startswith("exit_heads.")
        })
        model.load_state_dict(state, strict=True)
    return model


def make_loader(dataset, indices, batch_size, shuffle, workers, seed, pin_memory):
    if indices is not None:
        dataset = Subset(dataset, indices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def classifier_input_width(classifier):
    first = classifier if isinstance(classifier, nn.Linear) else classifier[0]
    return first.in_features


class PackedLinear(nn.Module):
    """Stack independent equal-sized classifiers for one batched operation."""

    def __init__(self, layers):
        super().__init__()
        self.weight = nn.Parameter(torch.stack([layer.weight.detach() for layer in layers]))
        self.bias = nn.Parameter(torch.stack([layer.bias.detach() for layer in layers]))

    def forward(self, inputs):
        return torch.baddbmm(self.bias.unsqueeze(1), inputs, self.weight.transpose(1, 2))

    @torch.no_grad()
    def copy_to(self, layers):
        weights, biases = self.weight.cpu(), self.bias.cpu()
        for layer, weight, bias in zip(layers, weights, biases):
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)


class PackedExitClassifiers(nn.Module):
    """Train each exit independently with batched linear layers for its stage."""

    def __init__(self, model):
        super().__init__()
        self.num_exits = len(model.exit_ids)
        self.layouts = []
        self.groups = nn.ModuleList()
        classifiers = (head.classifier for head in model.exit_heads.values())
        for width, group in groupby(classifiers, key=classifier_input_width):
            layers = list(group)
            self.layouts.append((len(layers), width))
            if isinstance(layers[0], nn.Linear):
                self.groups.append(PackedLinear(layers))
            else:
                self.groups.append(nn.Sequential(
                    PackedLinear([classifier[0] for classifier in layers]),
                    nn.ReLU(),
                    PackedLinear([classifier[2] for classifier in layers]),
                ))

    def forward(self, features):
        widths = [count * width for count, width in self.layouts]
        pooled_groups = features.split(widths, dim=1)
        return torch.cat([
            group(pooled.reshape(features.size(0), count, width).transpose(0, 1).contiguous())
            for group, pooled, (count, width) in zip(self.groups, pooled_groups, self.layouts)
        ])

    def copy_to(self, model):
        classifiers = (head.classifier for head in model.exit_heads.values())
        for group, (count, _) in zip(self.groups, self.layouts):
            layers = [next(classifiers) for _ in range(count)]
            if isinstance(group, PackedLinear):
                group.copy_to(layers)
            else:
                group[0].copy_to([classifier[0] for classifier in layers])
                group[2].copy_to([classifier[2] for classifier in layers])


def cache_exit_inputs(model, loader, device):
    """Keep CPU pooled features in loader order and save the frozen final predictions."""
    model.eval()
    samples = len(loader.dataset)
    width = sum(classifier_input_width(head.classifier) for head in model.exit_heads.values())
    features = torch.empty((samples, width), dtype=torch.float32)
    targets = torch.empty(samples, dtype=torch.long)
    final_predictions = torch.empty(samples, dtype=torch.long)

    offset = 0
    with torch.no_grad():
        for images, labels in loader:
            final, _, pooled = model.forward_with_features(images.to(device), return_exits=False)
            batch_end = offset + labels.size(0)
            features[offset:batch_end] = torch.cat(list(pooled.values()), dim=1).cpu()
            targets[offset:batch_end] = labels
            final_predictions[offset:batch_end] = final.argmax(dim=1).cpu()
            offset = batch_end

    if offset != samples or samples == 0:
        raise RuntimeError("Feature collection did not cover the full dataset split.")
    return TensorDataset(features, targets, final_predictions)


def compute_cached_epoch(classifiers, loader, device, optimizer=None):
    training = optimizer is not None
    classifiers.train(training)

    n = classifiers.num_exits
    correct = torch.zeros(n, dtype=torch.long)
    loss_sums = torch.zeros(n, dtype=torch.float64)
    final_correct = 0
    total = 0

    for features, labels, final_predictions in loader:
        final_correct += int((final_predictions == labels).sum().item())
        labels = labels.to(device)
        features = features.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = classifiers(features)
            expanded_labels = labels.unsqueeze(0).expand(n, -1).reshape(-1)
            per_example = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                expanded_labels,
                reduction="none",
            ).reshape(n, labels.size(0))
            loss = per_example.mean()
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite exit-head training loss.")
            if training:
                loss.backward()
                optimizer.step()

        loss_sums += per_example.detach().sum(dim=1).cpu().double()
        correct += (logits.detach().argmax(dim=2) == labels[None, :]).sum(dim=1).cpu()
        total += labels.size(0)

    if total == 0:
        raise RuntimeError("Dataset split is empty.")
    return {
        "loss": (loss_sums / total).tolist(),
        "accuracy": (correct.double() / total).tolist(),
        "mean_loss": float(loss_sums.sum().item() / (total * n)),
        "mean_accuracy": float(correct.sum().item() / (total * n)),
        "final_accuracy": final_correct / total,
        "samples": total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--architecture", choices=("linear", "mlp"))
    parser.add_argument(
        "--hidden-multiplier", type=float,
        help="For MLP heads, multiply each stage's channel count to get the hidden width.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--report-dir", type=Path, default=Path("evaluations"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--download", action="store_true")
    devices = ("auto", "cpu", "cuda", "directml")
    parser.add_argument("--device", choices=devices, default="auto", help="Frozen feature extraction device.")
    parser.add_argument(
        "--head-device", choices=devices, default="auto",
        help="Optimization device. Auto uses CPU with DirectML extraction and otherwise the extraction device.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Epochs and batch size must be positive; workers nonnegative.")
    if (
        not np.isfinite(args.lr) or args.lr <= 0
        or not np.isfinite(args.weight_decay) or args.weight_decay < 0
    ):
        parser.error("Learning rate must be positive and weight decay nonnegative.")

    settings = runpy.run_path(str(args.config))
    architecture = args.architecture or settings.get("RESNET_EXIT_HEAD_ARCHITECTURE", "linear")
    hidden_multiplier = args.hidden_multiplier
    if hidden_multiplier is None:
        hidden_multiplier = settings.get("RESNET_EXIT_HEAD_HIDDEN_MULTIPLIER", 1.0)

    source_model, source, dataset_name, _ = load_model(args.model, "cpu")
    if source.get("exit_heads_trained", False):
        raise ValueError("Source checkpoint already has trained heads; use an untrained source.")

    seed = args.seed if args.seed is not None else int(source.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = initialize_exit_heads(source_model, source, architecture, hidden_multiplier)
    del source_model
    suffix = "_exit_heads"
    if model.exit_head_architecture == "mlp":
        multiplier = str(model.exit_head_hidden_multiplier).removesuffix(".0")
        suffix += f"_mlp_x{multiplier}"
    output_path = args.output_dir / f"{args.model.stem}{suffix}.pt"
    report_path = args.report_dir / f"{output_path.stem}_clean_test.csv"
    history_path = args.report_dir / f"{output_path.stem}_training.json"
    for path in (output_path, report_path, history_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    extraction_device, extraction_label = choose_device(args.device)
    head_device_name = args.head_device
    if head_device_name == "auto":
        head_device_name = "cpu" if extraction_label == "directml" else extraction_label
    head_device, head_label = choose_device(head_device_name)

    # Store the original frozen state, including BatchNorm running statistics.
    original_frozen = {
        name: value.cpu().clone()
        for name, value in source["model_state_dict"].items()
        if not name.startswith("exit_heads.")
    }
    dataset_cls = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    train_indices = source["train_indices"]
    val_indices = source["validation_indices"]
    if not train_indices or not val_indices or sorted([*train_indices, *val_indices]) != list(range(50_000)):
        raise ValueError("Expected nonempty checkpoint splits partitioning all 50,000 training images.")

    mean = source["normalization_mean"]
    std = source["normalization_std"]
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    # The same deterministic preprocessing is used for every feature cache.
    train_data = dataset_cls(
        root=str(cifar_root(args.data_root, dataset_name)), train=True, download=args.download,
        transform=transform,
    )
    if source.get("class_names") != list(train_data.classes):
        raise ValueError("Checkpoint class ordering does not match CIFAR dataset.")
    test_data = dataset_cls(
        root=str(cifar_root(args.data_root, dataset_name)), train=False, download=args.download,
        transform=transform,
    )
    print(f"Source: {args.model}", flush=True)
    print(
        f"Dataset: {dataset_name}; feature extraction: {extraction_label}; "
        f"head optimization: {head_label}",
        flush=True,
    )
    print(
        f"Training {len(model.exit_ids)} {model.exit_head_architecture} heads; "
        "frozen backbone and BatchNorm",
        flush=True,
    )

    model.requires_grad_(False).to(extraction_device)
    pin = extraction_label == "cuda"
    print(f"Extracting pooled features for {len(train_indices):,} training images.", flush=True)
    train_features = cache_exit_inputs(
        model, make_loader(train_data, train_indices, args.batch_size, False, args.workers, seed, pin),
        extraction_device,
    )
    print(f"Extracting pooled features for {len(val_indices):,} validation images.", flush=True)
    val_features = cache_exit_inputs(
        model, make_loader(train_data, val_indices, args.batch_size, False, args.workers, seed, pin),
        extraction_device,
    )
    del train_data

    model.cpu()
    classifiers = PackedExitClassifiers(model).to(head_device)
    optimizer = torch.optim.Adam(
        classifiers.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    train_loader = make_loader(train_features, None, args.batch_size, True, 0, seed, False)
    validation_loader = make_loader(val_features, None, args.batch_size, False, 0, seed, False)

    # Each classifier has its own best validation snapshot.
    best_accuracy = [-1.0] * len(model.exit_ids)
    best_loss = [float("inf")] * len(model.exit_ids)
    best_epoch = [0] * len(model.exit_ids)
    best_states = {}
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = compute_cached_epoch(classifiers, train_loader, head_device, optimizer)
        val_metrics = compute_cached_epoch(classifiers, validation_loader, head_device)
        classifiers.copy_to(model)

        for i, exit_id in enumerate(model.exit_ids):
            acc, loss = val_metrics["accuracy"][i], val_metrics["loss"][i]
            if (acc > best_accuracy[i] or
                (acc == best_accuracy[i] and loss < best_loss[i])):
                best_accuracy[i], best_loss[i], best_epoch[i] = acc, loss, epoch
                best_states[exit_id] = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.exit_heads[exit_id].state_dict().items()
                }

        history.append({
            "epoch": epoch,
            "train_mean_loss": train_metrics["mean_loss"],
            "train_mean_accuracy": train_metrics["mean_accuracy"],
            "validation_mean_loss": val_metrics["mean_loss"],
            "validation_mean_accuracy": val_metrics["mean_accuracy"],
            "validation_final_accuracy": val_metrics["final_accuracy"],
        })
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"head train acc={train_metrics['mean_accuracy']:.2%} | "
            f"head val acc={val_metrics['mean_accuracy']:.2%} | "
            f"frozen final val acc={val_metrics['final_accuracy']:.2%}",
            flush=True,
        )

    for exit_id in model.exit_ids:
        model.exit_heads[exit_id].load_state_dict(best_states[exit_id], strict=True)
    model.eval()

    # Invariant: all backbone, BN and final-classifier tensors are unchanged.
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    changed = [
        name for name, before in original_frozen.items()
        if not torch.equal(before, final_state[name])
    ]
    if changed:
        raise RuntimeError(f"Frozen tensors changed: {changed[:10]}")
    del train_loader, validation_loader, train_features, val_features
    model.to(extraction_device)
    print(f"Extracting pooled features for {len(test_data):,} clean test images.", flush=True)
    test_features = cache_exit_inputs(
        model, make_loader(test_data, None, args.batch_size, False, args.workers, seed, pin),
        extraction_device,
    )
    test_classifiers = PackedExitClassifiers(model.cpu()).to(head_device)
    test_loader = make_loader(test_features, None, args.batch_size, False, 0, seed, False)
    test_metrics = compute_cached_epoch(test_classifiers, test_loader, head_device)

    # Preserve original backbone training history and source metadata as-is.
    result = dict(source)
    result.update({
        "model_name": output_path.stem,
        "model_state_dict": final_state,
        "exit_heads_trained": True,
        "exit_head_architecture": model.exit_head_architecture,
        "exit_head_hidden_multiplier": model.exit_head_hidden_multiplier,
        "exit_heads_training": {
            "source_checkpoint": args.model.name,
            "optimizer": "Adam",
            "feature_extraction_device": extraction_label,
            "head_optimization_device": head_label,
            "torch_version": str(torch.__version__),
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": seed,
            "trained_on": "clean CIFAR official train split; deterministic preprocessing",
            "model_selected_on": "checkpoint's original validation split; per-head best accuracy",
            "best_epoch_by_exit": dict(zip(model.exit_ids, best_epoch)),
            "best_validation_accuracy_by_exit": dict(zip(model.exit_ids, best_accuracy)),
            "history": history,
        },
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".pt.tmp")
    torch.save(result, tmp_path)
    tmp_path.replace(output_path)

    with report_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["exit_number", "exit_id", "best_epoch", "validation_accuracy", "clean_test_accuracy"])
        for i, exit_id in enumerate(model.exit_ids):
            writer.writerow([i + 1, exit_id, best_epoch[i], best_accuracy[i], test_metrics["accuracy"][i]])
        writer.writerow([len(model.exit_ids) + 1, "final", "", "", test_metrics["final_accuracy"]])
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"Final classifier clean test accuracy: {test_metrics['final_accuracy']:.2%}")
    print(f"Average exit-head clean test accuracy: {test_metrics['mean_accuracy']:.2%}")
    print(f"Checkpoint saved: {output_path}")
    print(f"Per-head clean-test report: {report_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
