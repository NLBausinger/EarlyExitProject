"""Train and evaluate two ResNet-56 exits using a saved clean baseline."""

import argparse
import json
from math import prod
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.resnet56 import save_checkpoint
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


def train_heads(model, dataloader, device, epochs, learning_rate):
    # Keep the backbone frozen and its batch-normalization statistics fixed.
    model.train_exit_heads()
    heads = [model.exit_heads[exit_id] for exit_id in EXIT_BLOCKS.values()]
    optimizer = torch.optim.Adam(
        [parameter for head in heads for parameter in head.parameters()],
        lr=learning_rate,
    )
    # The two head losses only need features through the second exit.
    path = TwoExitPath(model, stop_after=max(EXIT_BLOCKS))
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = sum(criterion(logits, labels) for logits in path(images))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        print(
            f"Head training epoch {epoch}/{epochs} | "
            f"summed loss={total_loss / len(dataloader.dataset):.4f}",
            flush=True,
        )


def count_flops(path, image):
    analysis = FlopCountAnalysis(path, image)
    # A residual addition costs one FLOP per element. Padding moves data.
    analysis.set_op_handle(
        "aten::add", lambda inputs, outputs: prod(get_shape(outputs[0])),
        "aten::pad", None,
    )
    return analysis.uncalled_modules_warnings(False).total()


@torch.no_grad()
def evaluate_early_exits(
    model, dataloader, device="cuda", threshold=0.9, report_path=None
):
    """Simulate confidence-based routing and compare with the final classifier."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1].")

    model.to(device).eval()
    path = TwoExitPath(model)
    dummy_input = torch.zeros(1, 3, 32, 32, device=device)
    # The baseline runs only the backbone and final classifier.
    full_cost = count_flops(model, dummy_input)
    # Each path includes all heads visited before the chosen exit.
    exit_costs = [
        count_flops(TwoExitPath(model, depth), dummy_input)
        for depth in (*EXIT_BLOCKS, len(model.blocks))
    ]

    exit_counts = torch.zeros(3, dtype=torch.long, device=device)
    correct_counts = torch.zeros_like(exit_counts)
    policy_correct = underthinking = overthinking = 0
    total_images = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        # Collect all predictions for comparison, then simulate routing per image.
        first, second, final = path(images)
        logits = torch.stack((first, second, final), dim=1)
        predictions = logits.argmax(dim=-1)
        correct = predictions.eq(labels[:, None])
        confidence = logits[:, :2].softmax(dim=-1).amax(dim=-1)
        # Start with the final fallback and let the first qualifying head win.
        chosen = torch.where(confidence[:, 1] >= threshold, 1, 2)
        chosen = torch.where(confidence[:, 0] >= threshold, 0, chosen)
        chosen_correct = correct.gather(1, chosen[:, None]).squeeze(1)

        exit_counts += chosen[:, None].eq(
            torch.arange(3, device=device)
        ).sum(dim=0)
        correct_counts += correct.sum(dim=0)
        policy_correct += chosen_correct.sum().item()
        # Underthinking means the final classifier would have corrected an early error.
        underthinking += ((chosen < 2) & ~chosen_correct & correct[:, 2]).sum().item()
        # Overthinking means a correct earlier prediction became a wrong chosen one.
        earlier_correct = (correct[:, 0] & (chosen > 0)) | (
            correct[:, 1] & (chosen > 1)
        )
        overthinking += (~chosen_correct & earlier_correct).sum().item()
        total_images += labels.numel()

    if total_images == 0:
        raise ValueError("The dataloader is empty.")

    counts = exit_counts.tolist()
    average_compute = sum(
        cost * count for cost, count in zip(exit_costs, counts)
    ) / total_images
    savings = 1 - average_compute / full_cost
    accuracies = [count / total_images for count in correct_counts.tolist()]
    policy_accuracy = policy_correct / total_images
    accuracy_delta = policy_accuracy - accuracies[-1]

    exits = {
        name: {
            "count": count,
            "fraction": count / total_images,
            "head_accuracy": accuracy,
            "estimated_path_flops": cost,
        }
        for name, count, accuracy, cost in zip(
            (*EXIT_BLOCKS.values(), "final"), counts, accuracies, exit_costs
        )
    }
    print(f"Confidence threshold: {threshold:g}")
    for name, metrics in exits.items():
        print(
            f"{name}: {metrics['fraction']:.2%} of samples exited | "
            f"head accuracy on all samples={metrics['head_accuracy']:.2%} | "
            f"path cost={metrics['estimated_path_flops']:,.0f} FLOPs"
        )
    print(f"Full-depth baseline compute: {full_cost:,.0f} FLOPs")
    print(f"Average early-exit compute: {average_compute:,.0f} FLOPs")
    print(f"Estimated compute savings: {savings:.2%}")
    print(f"Full-depth accuracy: {accuracies[-1]:.2%}")
    print(f"Early-exit accuracy: {policy_accuracy:.2%}")
    print(f"Accuracy delta: {accuracy_delta * 100:+.2f} percentage points")
    print(f"Underthinking count: {underthinking}")
    print(f"Overthinking count: {overthinking}")
    if report_path is not None:
        report = {
            "threshold": threshold,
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
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {report_path}")
    return average_compute, savings, accuracy_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--output-model", type=Path,
        help="Base checkpoint path. The confidence threshold is appended to the stem.",
    )
    parser.add_argument("--train-heads-epochs", type=int, default=0)
    parser.add_argument("--head-learning-rate", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    if args.train_heads_epochs < 0 or not 0 < args.head_learning_rate < float("inf"):
        parser.error("Use nonnegative epochs and a positive, finite learning rate.")
    if bool(args.train_heads_epochs) != bool(args.output_model):
        parser.error("--train-heads-epochs and --output-model must be used together.")
    if not 0 <= args.threshold <= 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use a threshold in [0, 1], a positive batch size, and nonnegative workers.")
    threshold_tag = f"_threshold_{args.threshold}"
    if args.output_model:
        output = args.output_model
        args.output_model = output.with_name(
            f"{output.stem.removesuffix(threshold_tag)}{threshold_tag}{output.suffix}"
        )
        if args.output_model.exists():
            parser.error(f"{args.output_model} already exists. Choose a new checkpoint path.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA environment.")

    device = torch.device(args.device)
    model, checkpoint, dataset_name, _ = load_model(args.model, device)
    dataset_class = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            checkpoint["normalization_mean"], checkpoint["normalization_std"]
        ),
    ])

    def make_loader(split, generator=None):
        dataset = dataset_class(
            root=str(args.data_root), train=split != "test", transform=transform
        )
        # Reuse the baseline split to keep head training and validation separate.
        if split != "test":
            dataset = Subset(dataset, checkpoint[f"{split}_indices"])
        return DataLoader(
            dataset, batch_size=args.batch_size, shuffle=split == "train",
            generator=generator, num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )

    if args.train_heads_epochs:
        generator = torch.Generator().manual_seed(checkpoint["seed"])
        train_heads(
            model, make_loader("train", generator), device,
            args.train_heads_epochs, args.head_learning_rate,
        )
        checkpoint.update(
            model_state_dict=model.state_dict(),
            exit_heads_trained=True,
            trained_exit_ids=list(EXIT_BLOCKS.values()),
            model_name=args.output_model.stem,
        )
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(args.output_model, checkpoint)
        print(f"Saved two-exit checkpoint to {args.output_model}")
    elif not set(EXIT_BLOCKS.values()).issubset(checkpoint.get("trained_exit_ids", [])):
        parser.error("This checkpoint needs trained heads. Use --train-heads-epochs and --output-model.")

    print(f"Evaluating clean {dataset_name} {args.split} split")
    evaluated_checkpoint = args.output_model or args.model
    report_stem = evaluated_checkpoint.stem.removesuffix(threshold_tag)
    report_path = evaluated_checkpoint.with_name(
        f"{report_stem}_{args.split}{threshold_tag}_metrics.json"
    )
    evaluate_early_exits(
        model, make_loader(args.split), device, args.threshold, report_path
    )


if __name__ == "__main__":
    main()
