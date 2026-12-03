"""Train all 82 linear exits of a frozen CIFAR ResNet-56 and save each joint epoch."""

import argparse
import math
import os
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.resnet56 import ALL_EXIT_IDS, ResNet56, save_checkpoint
from models.train_exit_heads import write_history
from utils.cifar_paths import cifar_root
from utils.eval_model import choose_device, load_model
from utils.experiment_data import file_sha256
from utils.experiment_refs import training_data
from utils.train_exit_heads import (
    PackedExitClassifiers, cache_exit_inputs, compute_cached_epoch, make_loader,
)


def expand_backbone(backbone, checkpoint, classes):
    """Reuse the trained feature extractor and final classifier; initialize every exit anew."""
    model = ResNet56(classes, pooling_mode=checkpoint["config"]["RESNET_TRAINING_POOLING_MODE"],
                     exit_ids=ALL_EXIT_IDS, exit_head_architecture="linear")
    model.stem = backbone.stem
    model.blocks = backbone.blocks
    model.final_head = backbone.final_head
    # Optimization operates on a separate set of packed classifier parameters.
    return model.requires_grad_(False).eval()


def train(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device, _ = choose_device(args.device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    backbone, checkpoint, dataset, classes = load_model(args.model, "cpu")
    if checkpoint.get("exit_heads_trained"):
        raise ValueError("Supply a clean backbone checkpoint, before exit-head training.")
    seed = int(checkpoint["seed"])
    torch.manual_seed(seed)
    model = expand_backbone(backbone, checkpoint, classes)
    run = args.run_dir or args.model.parent.with_name(f"{args.model.parent.name}-82-linear-heads")
    if run.exists():
        raise FileExistsError(f"Run directory already exists: {run}. Choose a fresh --run-dir.")

    official, train_ids, val_ids = training_data(dataset, cifar_root(args.data_root, dataset), checkpoint)
    if not train_ids or not val_ids:
        raise ValueError("Both the training and validation splits must contain images.")
    run.mkdir(parents=True, exist_ok=False)
    heads_dir = run / "heads"
    heads_dir.mkdir()
    metrics_dir = run / "metrics"
    metrics_dir.mkdir()

    # Save the 82-site layout once. All epoch files use the existing loader's
    # relative-path and checksum format, so the whole run can be moved together.
    base_path = run / "backbone.pt"
    source = {"path": os.path.relpath(args.model, run), "sha256": file_sha256(args.model)}
    save_checkpoint(base_path, {
        **checkpoint, "source_backbone": source, "model_name": run.name,
        "model_state_dict": model.state_dict(), "exit_ids": list(ALL_EXIT_IDS),
        "exit_head_architecture": "linear", "exit_head_hidden_multiplier": 1.0,
        "exit_heads_trained": False,
        "config": {**checkpoint["config"], "RESNET_EXIT_LOCATIONS": ALL_EXIT_IDS,
                   "RESNET_EXIT_HEAD_ARCHITECTURE": "linear"},
    })
    base_hash = file_sha256(base_path)
    history = {
        "dataset": dataset, "exit_ids": list(ALL_EXIT_IDS), "architecture": "linear",
        "source_backbone": source, "base_sha256": base_hash, "seed": seed,
        "optimizer": "Adam", "learning_rate": args.head_learning_rate, "weight_decay": 0.0,
        "loss": "cross entropy averaged over samples and heads", "batch_size": args.batch_size,
        "epochs_planned": args.epochs, "train_samples": len(train_ids), "validation_samples": len(val_ids),
        "torch_version": str(torch.__version__), "device": str(device), "epochs": [],
    }
    print(f"{dataset}: {len(ALL_EXIT_IDS)} linear heads, {args.epochs} epochs. Output: {run}", flush=True)
    model.to(device)
    loaders = []
    for split, indices in (("train", train_ids), ("validation", val_ids)):
        print(f"Caching frozen features for {len(indices):,} {split} images...", flush=True)
        images = make_loader(official, indices, args.batch_size, False, args.workers, seed, device.type == "cuda")
        cached = cache_exit_inputs(model, images, device)
        loaders.append(make_loader(cached, None, args.batch_size, split == "train", 0, seed, False))
    train_loader, val_loader = loaders
    model.cpu()
    classifiers = PackedExitClassifiers(model).to(device)
    optimizer = torch.optim.Adam(classifiers.parameters(), lr=args.head_learning_rate)

    for epoch in range(1, args.epochs + 1):
        training = compute_cached_epoch(classifiers, train_loader, device, optimizer)
        validation = compute_cached_epoch(classifiers, val_loader, device)
        classifiers.copy_to(model)
        snapshot = heads_dir / f"epoch_{epoch:03d}.pt"
        save_checkpoint(snapshot, {
            "format": "resnet56_exit_heads_v1", "epoch": epoch, "base_checkpoint": "../backbone.pt",
            "base_sha256": base_hash, "exit_head_architecture": "linear",
            "exit_heads": {name: model.exit_heads[name].state_dict() for name in ALL_EXIT_IDS},
        })
        # Per-exit accuracy and loss arrays use the same order as history["exit_ids"].
        history["epochs"].append({"epoch": epoch, "checkpoint": str(snapshot.relative_to(run)),
                                  "train": training, "validation": validation})
        write_history(metrics_dir / "training_history.json", history)
        print(f"Epoch {epoch}/{args.epochs} | mean head train accuracy {training['mean_accuracy']:.2%}"
              f" | mean head validation accuracy {validation['mean_accuracy']:.2%}"
              f" | full-depth validation accuracy {validation['final_accuracy']:.2%} | saved {snapshot.name}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Clean CIFAR-10 or CIFAR-100 backbone")
    parser.add_argument("--run-dir", type=Path, help="New run directory, default: sibling of source run")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--head-learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4, help="Image-loading workers for feature extraction")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use positive epochs and batch size, and nonnegative workers.")
    if not math.isfinite(args.head_learning_rate) or args.head_learning_rate <= 0:
        parser.error("Use a positive, finite learning rate.")
    train(args)


if __name__ == "__main__":
    main()
