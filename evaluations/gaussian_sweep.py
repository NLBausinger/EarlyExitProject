"""Score frozen exit heads on the clean test set and all five levels of selected CIFAR-C corruptions."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from evaluations.compute_metrics import collect_exit_predictions, estimate_path_costs, score_threshold
from evaluations.evaluation_data import condition_details, make_loader
from evaluations.oracleMetrics import score_oracle
from models.train_exit_heads import VALIDATION_THRESHOLDS, source_version, write_history
from utils.eval_model import load_model


# The local official archives include the 15 main benchmark corruptions and four extras.
CIFAR_C_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression", "speckle_noise",
    "gaussian_blur", "spatter", "saturate",
)


def evaluate(checkpoint_path, args):
    model, checkpoint, dataset, _ = load_model(checkpoint_path, args.device)
    if checkpoint.get("exit_head_epoch") is None:
        raise ValueError(f"Expected an epoch snapshot from exit-head training: {checkpoint_path}")
    epoch = checkpoint["exit_head_epoch"]
    run_dir = checkpoint_path.parent.parent
    suffix = "cifar_c_test" if args.all_corruptions else "gaussian_test"
    directory = run_dir / "metrics" / f"epoch_{epoch:03d}_{suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    names = CIFAR_C_CORRUPTIONS if args.all_corruptions else ("gaussian_noise",)
    conditions = [(None, None)] + [(name, level) for name in names for level in range(1, 6)]
    costs = estimate_path_costs(model, args.device)
    code = source_version()
    code["source_sha256"]["evaluations/gaussian_sweep.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = {
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "epoch": epoch, "thresholds": list(VALIDATION_THRESHOLDS), "code_files": code["source_sha256"],
    }
    for index, (args.corruption, args.severity) in enumerate(conditions):
        filename = f"{args.corruption}_{args.severity}" if args.corruption else "clean"
        path = directory / f"{filename}.json"
        _, metadata = condition_details(args, str(checkpoint_path.relative_to(run_dir)), dataset)
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("evaluation") != identity or any(old.get(k) != v for k, v in metadata.items()):
                raise ValueError(f"Existing report belongs to a different evaluation: {path}")
            print(f"{dataset} epoch {epoch} [{index + 1}/{len(conditions)}] already complete: {path.name}", flush=True)
            continue
        loader = make_loader(args, checkpoint, dataset, "test")
        correct, confidence = collect_exit_predictions(model, loader, args.device)
        if len(correct) != 10000:
            raise ValueError(f"Expected 10,000 test images, received {len(correct)}")
        report = {
            **metadata, "evaluation": identity, "git_commit": code["git_commit"],
            "threshold_metrics": [score_threshold(correct, confidence, t, *costs) for t in VALIDATION_THRESHOLDS],
            "oracle": score_oracle(correct, *costs),
        }
        write_history(path, report)
        print(f"{dataset} epoch {epoch} [{index + 1}/{len(conditions)}] saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, nargs="+", required=True)
    parser.add_argument("--all-corruptions", action="store_true",
                        help="Evaluate all 19 CIFAR-C corruptions plus the clean baseline.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.workers < 0 or args.batch_size < 1:
        parser.error("Use nonnegative workers and a positive batch size.")
    args.split = "test"
    args.exclude_test_duplicates = False
    args.png_condition = None
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    for checkpoint_path in args.model:
        evaluate(checkpoint_path, args)


if __name__ == "__main__":
    main()
