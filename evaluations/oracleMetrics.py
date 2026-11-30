# Oracle metrics use the true label to select the earliest correct classifier
# for each image. If every classifier is wrong, the oracle charges the full
# path cost and records an incorrect prediction. This gives a hindsight
# benchmark for the accuracy and estimated compute of the trained exits.
"""Evaluate the earliest correct exit using the ground-truth labels."""

import argparse
import json
from pathlib import Path

import torch

from evaluations.compute_metrics import EXIT_BLOCKS, collect_exit_predictions, estimate_path_costs
from evaluations.evaluation_data import (
    add_data_arguments, condition_details, make_loader, validate_data_arguments,
)
from utils.eval_model import load_model


@torch.inference_mode()
def evaluate_oracle(model, dataloader, device):
    model.to(device).eval()
    costs = estimate_path_costs(model, device)
    correct, _ = collect_exit_predictions(model, dataloader, device)
    return score_oracle(correct, *costs)


def score_oracle(correct, baseline_cost, exit_costs):
    """Route each validation image to its earliest correct head, or charge full depth."""
    chosen = torch.where(correct[:, 1], 1, 2)
    chosen = torch.where(correct[:, 0], 0, chosen)
    exit_counts = chosen.bincount(minlength=3).tolist()
    samples = len(correct)
    if not samples:
        raise ValueError("The dataloader is empty.")
    no_correct_exit = (~correct.any(dim=1)).sum().item()
    full_correct = correct[:, 2].sum().item()

    # Weight each path's estimated FLOPs by the number of images routed to it.
    average_cost = sum(cost * count for cost, count in zip(exit_costs, exit_counts)) / samples
    oracle_accuracy = (samples - no_correct_exit) / samples
    full_accuracy = full_correct / samples
    return {
        "policy": "earliest_correct_oracle",
        "samples": samples,
        "no_correct_exit_count": no_correct_exit,
        "oracle_accuracy": oracle_accuracy,
        "full_depth_accuracy": full_accuracy,
        "accuracy_delta_percentage_points": 100 * (oracle_accuracy - full_accuracy),
        "estimated_full_depth_flops": baseline_cost,
        "estimated_average_oracle_flops": average_cost,
        "estimated_compute_savings_fraction": 1 - average_cost / baseline_cost,
        "exits": {
            name: {
                "count": count,
                "fraction": count / samples,
                "estimated_path_flops": cost,
            }
            for name, count, cost in zip(
                (*EXIT_BLOCKS.values(), "final"), exit_counts, exit_costs
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    add_data_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    validate_data_arguments(parser, args)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and nonnegative workers.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA environment.")

    device = torch.device(args.device)
    model, checkpoint, dataset_name, _ = load_model(args.model, device)
    if not set(EXIT_BLOCKS.values()).issubset(checkpoint.get("trained_exit_ids", [])):
        parser.error("Use a checkpoint with both stage exit heads trained.")

    loader = make_loader(args, checkpoint, dataset_name, args.split)
    tag, metadata = condition_details(args, args.model.name, dataset_name)
    print(f"Evaluating {dataset_name} {tag}")
    report = evaluate_oracle(model, loader, device)
    report.update(metadata)
    metrics_dir = args.model.parent / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    report_path = metrics_dir / f"{args.model.stem}_{tag}_oracle_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Oracle accuracy: {report['oracle_accuracy']:.2%}")
    print(f"Full-depth accuracy: {report['full_depth_accuracy']:.2%}")
    print(f"Estimated FLOP savings: {report['estimated_compute_savings_fraction']:.2%}")
    for name, metrics in report["exits"].items():
        print(f"{name}: {metrics['count']:,} images ({metrics['fraction']:.2%})")
    print(f"No correct prediction at any depth: {report['no_correct_exit_count']:,}")
    print(f"Saved oracle metrics to {report_path}")


if __name__ == "__main__":
    main()
