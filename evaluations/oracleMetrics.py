# Oracle metrics use the true label to select the earliest correct classifier
# for each image. If every classifier is wrong, the oracle charges the full
# path cost and records an incorrect prediction. This gives a hindsight
# benchmark for the accuracy and estimated compute of the trained exits.
"""Evaluate the earliest correct exit using the ground-truth labels."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from evaluations.compute_metrics import EXIT_BLOCKS, TwoExitPath, count_flops
from utils.eval_model import load_model


@torch.inference_mode()
def evaluate_oracle(model, dataloader, device):
    model.to(device).eval()
    path = TwoExitPath(model)
    dummy = torch.zeros(1, 3, 32, 32, device=device)
    # The baseline uses just the final classifier. Each oracle path also
    # includes the cost of any earlier heads it would have checked.
    baseline_cost = count_flops(model, dummy)
    exit_costs = [
        count_flops(TwoExitPath(model, depth), dummy)
        for depth in (*EXIT_BLOCKS, len(model.blocks))
    ]
    counts = torch.zeros(3, dtype=torch.long, device=device)
    full_correct = 0
    no_correct_exit = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        # Run all heads to compare their predictions with the same true label.
        # The exit decision below is simulated from those predictions.
        predictions = torch.stack([logits.argmax(1) for logits in path(images)], dim=1)
        correct = predictions.eq(labels[:, None])

        # Prefer the first correct head. The final path also covers images
        # for which every head is wrong, so count those separately.
        chosen = torch.where(correct[:, 1], 1, 2)
        chosen = torch.where(correct[:, 0], 0, chosen)
        counts += chosen.bincount(minlength=3)
        full_correct += correct[:, 2].sum().item()
        no_correct_exit += (~correct.any(dim=1)).sum().item()

    exit_counts = counts.tolist()
    samples = sum(exit_counts)
    if samples == 0:
        raise ValueError("The dataloader is empty.")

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
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and nonnegative workers.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA environment.")

    device = torch.device(args.device)
    model, checkpoint, dataset_name, _ = load_model(args.model, device)
    if not set(EXIT_BLOCKS.values()).issubset(checkpoint.get("trained_exit_ids", [])):
        parser.error("Use a checkpoint with both stage exit heads trained.")

    dataset_class = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    dataset = dataset_class(
        root=str(args.data_root),
        train=args.split == "validation",
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                checkpoint["normalization_mean"], checkpoint["normalization_std"]
            ),
        ]),
    )
    if args.split == "validation":
        # Recover the held-out subset from the baseline's original train split.
        dataset = Subset(dataset, checkpoint["validation_indices"])
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    report = evaluate_oracle(model, loader, device)
    report.update(dataset=dataset_name, split=args.split, checkpoint=args.model.name)
    report_path = args.model.with_name(f"{args.model.stem}_{args.split}_oracle_metrics.json")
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
