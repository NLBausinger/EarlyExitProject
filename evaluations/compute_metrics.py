"""Train and evaluate two ResNet-56 exits using a saved clean baseline."""

import argparse
import json
from math import prod
from os.path import relpath
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape
from torch import nn

from models.resnet56 import save_checkpoint
from evaluations.evaluation_data import (
    add_data_arguments, check_batch_labels, condition_details, make_loader, validate_data_arguments,
)
from utils.eval_model import load_model


# One-based block depths in the backbone, mapped to existing head IDs.
EXIT_BLOCKS = {
    9: "stage1_block9_output",
    18: "stage2_block9_output",
}


class TwoExitPath(nn.Module):
    """Run the active heads in order, up to a selected depth."""

    def __init__(self, model, stop_after=None):
        super().__init__()
        self.model = model
        self.stop_after = len(model.blocks) if stop_after is None else stop_after

    def forward(self, images):
        features = self.model.stem(images)
        logits = []
        for depth, block in enumerate(self.model.blocks, start=1):
            features, _ = block(features)
            if depth in EXIT_BLOCKS:
                logits.append(self.model.exit_heads[EXIT_BLOCKS[depth]](features))
            if depth == self.stop_after:
                break
        if self.stop_after == len(self.model.blocks):
            logits.append(self.model.final_head(features))
        return tuple(logits)


def train_head_epochs(model, dataloader, device, epochs, learning_rate):
    """Yield after each epoch so callers can score or save these exact weights."""
    # Keep the backbone frozen and its batch-normalization statistics fixed.
    heads = [model.exit_heads[exit_id] for exit_id in EXIT_BLOCKS.values()]
    optimizer = torch.optim.Adam(
        [parameter for head in heads for parameter in head.parameters()],
        lr=learning_rate,
    )
    # The two head losses only need features through the second exit.
    path = TwoExitPath(model, stop_after=max(EXIT_BLOCKS))
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        # Validation uses eval mode. Restore head training without enabling backbone BN.
        model.train_exit_heads()
        total_loss = 0.0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = sum(criterion(logits, labels) for logits in path(images))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        average_loss = total_loss / len(dataloader.dataset)
        print(
            f"Head training epoch {epoch}/{epochs} | summed loss={average_loss:.4f}",
            flush=True,
        )
        yield {"epoch": epoch, "summed_loss": average_loss}


def train_heads(model, dataloader, device, epochs, learning_rate):
    return list(train_head_epochs(model, dataloader, device, epochs, learning_rate))


def count_flops(path, image):
    analysis = FlopCountAnalysis(path, image)
    # A residual addition costs one FLOP per element. Padding moves data.
    analysis.set_op_handle(
        "aten::add", lambda inputs, outputs: prod(get_shape(outputs[0])),
        "aten::pad", None,
    )
    return analysis.uncalled_modules_warnings(False).total()


@torch.no_grad()
def estimate_path_costs(model, device):
    model.eval()
    image = torch.zeros(1, 3, 32, 32, device=device)
    baseline = count_flops(model, image)
    costs = [count_flops(TwoExitPath(model, depth), image)
             for depth in (*EXIT_BLOCKS, len(model.blocks))]
    return baseline, costs


@torch.no_grad()
def collect_exit_predictions(model, dataloader, device):
    """Cache only correctness and confidence so every cutoff sees the same predictions."""
    model.eval()
    path = TwoExitPath(model)
    correct_batches = []
    confidence_batches = []
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        check_batch_labels(labels, images)
        logits = torch.stack(path(images), dim=1)
        correct_batches.append(logits.argmax(dim=-1).eq(labels[:, None]))
        confidence_batches.append(logits[:, :2].softmax(dim=-1).amax(dim=-1))
    if not correct_batches:
        raise ValueError("The dataloader is empty.")
    return torch.cat(correct_batches), torch.cat(confidence_batches)


def score_threshold(correct, confidence, threshold, full_cost, exit_costs):
    """Simulate first-confident-exit routing and return the single-policy report."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1].")
    chosen = torch.where(confidence[:, 1] >= threshold, 1, 2)
    chosen = torch.where(confidence[:, 0] >= threshold, 0, chosen)
    chosen_correct = correct.gather(1, chosen[:, None]).squeeze(1)
    routed = chosen[:, None].eq(torch.arange(3, device=chosen.device))
    exit_counts = routed.sum(dim=0)
    wrong_routed_counts = (routed & ~chosen_correct[:, None]).sum(dim=0)
    correct_counts = correct.sum(dim=0)
    policy_correct = chosen_correct.sum().item()
    total_images = len(chosen)

    # Count early mistakes the final head fixes, and correct earlier answers lost later.
    underthinking = ((chosen < 2) & ~chosen_correct & correct[:, 2]).sum().item()
    earlier_correct = (correct[:, 0] & (chosen > 0)) | (correct[:, 1] & (chosen > 1))
    overthinking = (~chosen_correct & earlier_correct).sum().item()
    counts = exit_counts.tolist()
    average_compute = sum(
        cost * count for cost, count in zip(exit_costs, counts)
    ) / total_images
    savings = 1 - average_compute / full_cost
    accuracies = [count / total_images for count in correct_counts.tolist()]
    policy_accuracy = policy_correct / total_images
    accuracy_delta = policy_accuracy - accuracies[-1]

    wrong_counts = wrong_routed_counts.tolist()
    early_count = sum(counts[:2])
    wrong_early = sum(wrong_counts[:2])
    exits = {
        name: {
            "count": count,
            "fraction": count / total_images,
            "head_accuracy": accuracy,
            "wrong_routed_count": wrong,
            "routed_error_fraction": wrong / count if count else None,
            "estimated_path_flops": cost,
        }
        for name, count, accuracy, cost, wrong in zip(
            (*EXIT_BLOCKS.values(), "final"), counts, accuracies, exit_costs, wrong_counts
        )
    }
    return {
        "threshold": threshold,
        "early_exit_count": early_count,
        "wrong_early_exit_count": wrong_early,
        "early_exit_error_fraction": wrong_early / early_count if early_count else None,
        "samples": total_images,
        "exits": exits,
        "estimated_full_depth_flops": full_cost,
        "estimated_average_policy_flops": average_compute,
        "estimated_compute_savings_fraction": savings,
        "full_depth_accuracy": accuracies[-1],
        "policy_accuracy": policy_accuracy,
        "accuracy_delta_percentage_points": accuracy_delta * 100,
        "underthinking_count": underthinking,
        "overthinking_count": overthinking,
    }


@torch.no_grad()
def evaluate_early_exits(
    model, dataloader, device="cuda", threshold=0.9, report_path=None, report_metadata=None
):
    """Simulate confidence-based routing and compare with the final classifier."""
    model.to(device)
    costs = estimate_path_costs(model, device)
    predictions = collect_exit_predictions(model, dataloader, device)
    report = {**(report_metadata or {}), **score_threshold(*predictions, threshold, *costs)}
    average_compute = report["estimated_average_policy_flops"]
    savings = report["estimated_compute_savings_fraction"]
    accuracy_delta = report["policy_accuracy"] - report["full_depth_accuracy"]
    print(f"Confidence threshold: {threshold:g}")
    for name, metrics in report["exits"].items():
        print(
            f"{name}: {metrics['fraction']:.2%} of samples exited | "
            f"head accuracy on all samples={metrics['head_accuracy']:.2%} | "
            f"path cost={metrics['estimated_path_flops']:,.0f} FLOPs"
        )
    print(f"Full-depth baseline compute: {costs[0]:,.0f} FLOPs")
    print(f"Average early-exit compute: {average_compute:,.0f} FLOPs")
    print(f"Estimated compute savings: {savings:.2%}")
    print(f"Full-depth accuracy: {report['full_depth_accuracy']:.2%}")
    print(f"Early-exit accuracy: {report['policy_accuracy']:.2%}")
    print(f"Accuracy delta: {accuracy_delta * 100:+.2f} percentage points")
    print(f"Wrong predictions among early exits: {report['wrong_early_exit_count']}/{report['early_exit_count']}")
    print(f"Underthinking count: {report['underthinking_count']}")
    print(f"Overthinking count: {report['overthinking_count']}")
    if report_path is not None:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {report_path}")
    return average_compute, savings, accuracy_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--output-model", type=Path,
        help="Path for the trained weights. The confidence threshold appears in the metrics filename.",
    )
    parser.add_argument("--train-heads-epochs", type=int, default=0)
    parser.add_argument("--head-learning-rate", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=0.9)
    add_data_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    validate_data_arguments(parser, args)

    if args.train_heads_epochs < 0 or not 0 < args.head_learning_rate < float("inf"):
        parser.error("Use nonnegative epochs and a positive, finite learning rate.")
    if bool(args.train_heads_epochs) != bool(args.output_model):
        parser.error("--train-heads-epochs and --output-model must be used together.")
    if not 0 <= args.threshold <= 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use a threshold in [0, 1], a positive batch size, and nonnegative workers.")
    threshold_tag = f"_threshold_{args.threshold}"
    if args.output_model:
        output = args.output_model
        history_path = output.with_name(f"{output.stem}_history.json")
        for path in (output, history_path):
            if path.exists():
                parser.error(f"{path} already exists. Choose a new checkpoint path.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA environment.")

    device = torch.device(args.device)
    model, checkpoint, dataset_name, _ = load_model(args.model, device)
    if args.train_heads_epochs:
        generator = torch.Generator().manual_seed(checkpoint["seed"])
        epochs = train_heads(
            model, make_loader(args, checkpoint, dataset_name, "train", generator), device,
            args.train_heads_epochs, args.head_learning_rate,
        )
        history = {
            "base_checkpoint": relpath(args.model, args.output_model.parent),
            "learning_rate": args.head_learning_rate,
            "epochs": epochs,
        }
        checkpoint.update(
            exit_head_training_history=history,
            model_state_dict=model.state_dict(),
            exit_heads_trained=True,
            trained_exit_ids=list(EXIT_BLOCKS.values()),
            model_name=args.output_model.stem,
        )
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(args.output_model, checkpoint)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(f"Saved two-exit checkpoint to {args.output_model}")
        print(f"Saved exit-head training history to {history_path}")
    elif not set(EXIT_BLOCKS.values()).issubset(checkpoint.get("trained_exit_ids", [])):
        parser.error("This checkpoint needs trained heads. Use --train-heads-epochs and --output-model.")

    evaluated_checkpoint = args.output_model or args.model
    tag, metadata = condition_details(args, evaluated_checkpoint.name, dataset_name)
    print(f"Evaluating {dataset_name} {tag}")
    metrics_dir = evaluated_checkpoint.parent / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    report_path = metrics_dir / f"{evaluated_checkpoint.stem}_{tag}{threshold_tag}_metrics.json"
    evaluate_early_exits(
        model, make_loader(args, checkpoint, dataset_name, args.split),
        device, args.threshold, report_path, metadata
    )


if __name__ == "__main__":
    main()
