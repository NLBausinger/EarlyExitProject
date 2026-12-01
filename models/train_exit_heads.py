"""Train two frozen-backbone exits and record clean validation curves after every epoch."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

if not __package__:
    # Support both direct execution and python -m models.train_exit_heads.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluations.compute_metrics import (
    EXIT_BLOCKS, collect_exit_predictions, estimate_path_costs, score_threshold, train_head_epochs,
)
from evaluations.oracleMetrics import score_oracle
from evaluations.evaluation_data import make_loader
from models.resnet56 import save_checkpoint
from utils.eval_model import load_model


# The denser grid is scored on clean validation. CIFAR-C uses the reporting thresholds.
VALIDATION_THRESHOLDS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 0.95, 0.99)
REPORT_THRESHOLDS = (0.50, 0.75, 0.90)


def source_version():
    """Record the checked-out revision and identify the actual sources, including local edits."""
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    files = (
        "models/train_exit_heads.py", "models/resnet56.py", "evaluations/compute_metrics.py",
        "evaluations/oracleMetrics.py", "evaluations/evaluation_data.py", "utils/eval_model.py", "utils/cifar_paths.py",
    )
    return {"git_commit": revision, "source_sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }}


def write_history(path, history):
    # Replace the previous JSON only after a complete document has been written.
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Frozen baseline checkpoint")
    parser.add_argument("--run-dir", required=True, type=Path, help="New training run directory")
    parser.add_argument("--head-layout", choices=("linear-mlp",),
                        help="Use a linear first exit and a one-hidden-layer ReLU second exit.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--head-learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use positive epochs and batch size, and nonnegative workers.")
    if not math.isfinite(args.head_learning_rate) or args.head_learning_rate <= 0:
        parser.error("Use a positive, finite learning rate.")
    if args.run_dir.exists():
        parser.error(f"{args.run_dir} already exists. Choose a fresh run directory.")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA environment.")
    device = torch.device(args.device)
    model, checkpoint, dataset, _ = load_model(args.model, device)
    if checkpoint.get("exit_heads_trained"):
        parser.error("Start head training from a baseline checkpoint.")
    seed = checkpoint["seed"]
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if args.head_layout == "linear-mlp":
        model.set_second_exit_mlp()

    train_loader = make_loader(args, checkpoint, dataset, "train", torch.Generator().manual_seed(seed))
    validation_loader = make_loader(args, checkpoint, dataset, "validation")
    # Only weights change. The computation cost of each path stays fixed across epochs.
    costs = estimate_path_costs(model, device)
    backbone_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    metadata = {
        "dataset": dataset, "split": "validation", "source": "clean",
        "corruption": None, "severity": None, "exclude_test_duplicates": False,
        "policy": "first_confident_exit", "run": args.run_dir.name,
        "backbone_checkpoint": os.path.relpath(args.model, args.run_dir),
        "backbone_sha256": backbone_hash,
        "exit_blocks": EXIT_BLOCKS,
        "exit_head_architecture": model.exit_head_architecture,
        "training": {
            "epochs_planned": args.epochs, "optimizer": "Adam",
            "learning_rate": args.head_learning_rate, "batch_size": args.batch_size,
            "seed": seed, "split_seed": checkpoint["config"].get("RESNET_SPLIT_SEED"),
            "train_samples": len(train_loader.dataset), "validation_samples": len(validation_loader.dataset),
            "workers": args.workers, "device": args.device, "torch_version": str(torch.__version__),
            "backbone_weight_decay": checkpoint["config"].get("RESNET_WEIGHT_DECAY"),
        },
        "code": source_version(),
    }

    args.run_dir.mkdir(parents=True, exist_ok=False)
    weights_dir = args.run_dir / "heads"
    weights_dir.mkdir()
    metrics_dir = args.run_dir / "metrics"
    metrics_dir.mkdir()
    histories = {t: {**metadata, "threshold": t, "epochs": []} for t in VALIDATION_THRESHOLDS}
    oracle = {**metadata, "policy": "earliest_correct_oracle", "epochs": []}
    for progress in train_head_epochs(model, train_loader, device, args.epochs, args.head_learning_rate):
        epoch = progress["epoch"]
        correct, confidence = collect_exit_predictions(model, validation_loader, device)
        weights_path = weights_dir / f"epoch_{epoch:03d}.pt"
        reports = {}
        for threshold in VALIDATION_THRESHOLDS:
            measures = score_threshold(correct, confidence, threshold, *costs)
            measures.pop("threshold")  # Stored once in this threshold's history.
            reports[threshold] = {
                "epoch": epoch, "checkpoint": str(weights_path.relative_to(args.run_dir)),
                "training_summed_loss": progress["summed_loss"], **measures,
            }

        # Both heads share a snapshot. Each report row references that same file.
        head_states = {}
        for name in EXIT_BLOCKS.values():
            state = model.exit_heads[name].state_dict()
            head_states[name] = {key: tensor.cpu() for key, tensor in state.items()}
        save_checkpoint(weights_path, {
            "format": "resnet56_exit_heads_v1", "epoch": epoch,
            "base_checkpoint": os.path.relpath(args.model, weights_dir),
            "base_sha256": backbone_hash,
            "exit_heads": head_states,
            "exit_head_architecture": model.exit_head_architecture,
        })
        # Score the very same predictions as the confidence policies without another forward pass.
        oracle["epochs"].append({
            "epoch": epoch, "checkpoint": str(weights_path.relative_to(args.run_dir)),
            **score_oracle(correct, *costs),
        })
        write_history(metrics_dir / "two_exits_validation_oracle_metrics.json", oracle)
        for threshold, row in reports.items():
            history = histories[threshold]
            history["epochs"].append(row)
            path = metrics_dir / f"two_exits_validation_threshold_{threshold}_metrics.json"
            write_history(path, history)
            print(f"Epoch {epoch} | threshold {threshold} | accuracy {row['policy_accuracy']:.2%} | "
                  f"estimated savings {row['estimated_compute_savings_fraction']:.2%}", flush=True)

    # Existing runs can regenerate these figures directly from the saved histories.
    try:
        from evaluations.plot_accuracy_compute import plot_run
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print("The validation reports are saved. Install matplotlib to generate the figures.")
    else:
        plot_run(args.run_dir)


if __name__ == "__main__":
    main()
