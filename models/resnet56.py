import argparse
import json
import math
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

if not __package__:
    # Direct execution starts with models/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.cifar_paths import cifar_root


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.txt"


BLOCK_TAPS = ("first", "second", "output")
ALL_EXIT_IDS = ("stem",) + tuple(
    f"stage{stage}_block{block}_{tap}"
    for stage in (1, 2, 3) for block in range(1, 10) for tap in BLOCK_TAPS
)
STAGE_EXIT_IDS = ("stage1_block9_output", "stage2_block9_output")


class Cutout:
    """Mask full squares at uniformly sampled positions on a normalized training image."""

    def __init__(self, length, holes):
        if type(length) is not int or not 1 <= length <= 32:
            raise ValueError("Cutout length must be an integer between 1 and 32.")
        if type(holes) is not int or holes < 1:
            raise ValueError("Cutout needs at least one hole.")
        self.length = length
        self.holes = holes

    def __call__(self, image):
        masked = image.clone()
        height, width = image.shape[-2:]
        for _ in range(self.holes):
            y = torch.randint(height - self.length + 1, ()).item()
            x = torch.randint(width - self.length + 1, ()).item()
            masked[:, y:y + self.length, x:x + self.length] = 0
        return masked


class ExitHead(nn.Module):
    def __init__(self, channels, num_classes, hidden_width=None):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        if hidden_width is None:
            self.classifier = nn.Linear(channels, num_classes)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(channels, hidden_width),
                nn.ReLU(),
                nn.Linear(hidden_width, num_classes),
            )

    def pool_features(self, features):
        return self.pool(features).flatten(1)

    def forward(self, features):
        return self.classifier(self.pool_features(features))


class Shortcut(nn.Module):
    """Subsample spatial dimensions and zero-pad channels."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        self.extra_channels = out_channels - in_channels

    def forward(self, x):
        x = x[:, :, ::self.stride, ::self.stride]
        left = self.extra_channels // 2
        right = self.extra_channels - left
        return F.pad(x, (0, 0, 0, 0, left, right))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else Shortcut(in_channels, out_channels, stride)
        )

    def forward(self, x):
        first = F.relu(self.bn1(self.conv1(x)))
        second = self.bn2(self.conv2(first))
        output = F.relu(second + self.shortcut(x))
        return output, (first, second, output)


class ResNet56(nn.Module):
    def __init__(
        self, num_classes, pooling_mode="AVERAGE", *,
        exit_head_architecture="linear", exit_head_hidden_multiplier=1.0, exit_ids=ALL_EXIT_IDS,
    ):
        super().__init__()

        if num_classes not in (10, 100):
            raise ValueError("Expected 10 or 100 classes.")
        if pooling_mode != "AVERAGE":
            raise NotImplementedError(
                "Only AVERAGE pooling is currently implemented."
            )

        if exit_head_architecture not in ("linear", "mlp", "linear-mlp"):
            raise ValueError("Unsupported exit head architecture.")
        if (
            isinstance(exit_head_hidden_multiplier, bool)
            or not isinstance(exit_head_hidden_multiplier, (int, float))
            or not math.isfinite(exit_head_hidden_multiplier)
            or exit_head_hidden_multiplier <= 0
        ):
            raise ValueError("Exit head hidden multiplier must be finite and positive.")
        self.exit_head_architecture = exit_head_architecture
        self.exit_head_hidden_multiplier = (
            float(exit_head_hidden_multiplier) if exit_head_architecture == "mlp" else 1.0
        )

        def make_exit_head(channels):
            width = None
            if exit_head_architecture == "mlp":
                width = max(1, round(channels * self.exit_head_hidden_multiplier))
            return ExitHead(channels, num_classes, width)

        self.stem = nn.Sequential(
            nn.Conv2d(
                3, 16, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList()
        if tuple(exit_ids) not in (STAGE_EXIT_IDS, ALL_EXIT_IDS):
            raise ValueError("Checkpoint exit order or locations do not match a supported layout.")
        self.exit_ids = list(exit_ids)
        self.exit_heads = nn.ModuleDict()
        if "stem" in self.exit_ids:
            self.exit_heads["stem"] = make_exit_head(16)

        in_channels = 16
        for stage, out_channels in enumerate((16, 32, 64), start=1):
            for block_number in range(1, 10):
                stride = (
                    2 if stage > 1 and block_number == 1 else 1
                )
                self.blocks.append(
                    ResidualBlock(in_channels, out_channels, stride)
                )
                for location in BLOCK_TAPS:
                    exit_id = (
                        f"stage{stage}_block{block_number}_{location}"
                    )
                    if exit_id in self.exit_ids:
                        self.exit_heads[exit_id] = make_exit_head(out_channels)
                in_channels = out_channels

        self.final_head = ExitHead(64, num_classes)
        if exit_head_architecture == "linear-mlp":
            self.set_second_exit_mlp()

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def set_second_exit_mlp(self):
        """Keep the stage-1 and final classifiers; give stage 2 one channel-width hidden layer."""
        if tuple(self.exit_ids) != STAGE_EXIT_IDS or not isinstance(
            self.exit_heads[STAGE_EXIT_IDS[0]].classifier, nn.Linear
        ):
            raise ValueError("The linear-mlp layout requires a linear first exit and two stage exits.")
        head = self.exit_heads[STAGE_EXIT_IDS[1]]
        if isinstance(head.classifier, nn.Linear):
            layer = head.classifier
            head.classifier = nn.Sequential(
                nn.Linear(layer.in_features, layer.in_features), nn.ReLU(),
                nn.Linear(layer.in_features, layer.out_features),
            ).to(layer.weight)
        self.exit_head_architecture = "linear-mlp"

    def forward(self, x, return_exits=False):
        final, exits, _ = self._forward(x, return_exits, return_features=False)
        return (final, exits) if return_exits else final

    def forward_with_features(self, x, return_exits=True):
        """Return final logits, optional intermediate logits, and pooled exit features."""
        return self._forward(x, return_exits, return_features=True)

    def _forward(self, x, return_exits, return_features):
        x = self.stem(x)
        exits = {}
        pooled_features = {}
        collect = return_exits or return_features

        def collect_exit(exit_id, feature_map):
            head = self.exit_heads[exit_id]
            if return_features:
                pooled = head.pool_features(feature_map)
                pooled_features[exit_id] = pooled
                if return_exits:
                    exits[exit_id] = head.classifier(pooled)
            else:
                exits[exit_id] = head(feature_map)

        if collect and "stem" in self.exit_heads:
            collect_exit("stem", x)

        for index, block in enumerate(self.blocks):
            x, features = block(x)
            if collect:
                start = 1 + 3 * index
                for exit_id, feature_map in zip(ALL_EXIT_IDS[start:start + 3], features):
                    if exit_id in self.exit_heads:
                        collect_exit(exit_id, feature_map)

        return self.final_head(x), exits, pooled_features

    def train_backbone(self):
        self.requires_grad_(True)
        self.exit_heads.requires_grad_(False)
        self.train()
        self.exit_heads.eval()

    def train_exit_heads(self):
        self.requires_grad_(False)
        self.eval()
        self.exit_heads.requires_grad_(True)
        self.exit_heads.train()


ARCHITECTURE_SETTINGS = {
    "RESNET_ARCHITECTURE": "cifar_resnet56",
    "RESNET_STEM_KERNEL_SIZE": 3,
    "RESNET_STEM_CHANNELS": 16,
    "RESNET_STEM_STRIDE": 1,
    "RESNET_NORMALIZATION_LAYER": "BATCH_NORM_2D",
    "RESNET_ACTIVATION": "RELU",
    "RESNET_STEM_EXIT_LOCATION": "AFTER_RELU",
    "RESNET_BLOCK_FIRST_EXIT_LOCATION": "AFTER_RELU",
    "RESNET_BLOCK_SECOND_EXIT_LOCATION": "BEFORE_SKIP_ADDITION",
    "RESNET_BLOCK_OUTPUT_EXIT_LOCATION": "AFTER_RELU",
    "RESNET_TRAINING_POOLING_MODE": "AVERAGE",
}

# Earlier baseline defaults; your config can override supported values.
TRAINING_DEFAULTS = {
    "RESNET_SEEDS": (42,),
    "RESNET_SPLIT_SEED": 42,
    "RESNET_TRAIN_SAMPLES": 45000,
    "RESNET_VALIDATION_SAMPLES": 5000,
    "RESNET_OPTIMIZER": "sgd",
    "RESNET_MOMENTUM": 0.9,
    "RESNET_WEIGHT_DECAY": 0.0001,
    "RESNET_BATCH_SIZE": 128,
    "RESNET_EPOCHS": 200,
    "RESNET_LR_SCHEDULER": "multistep",
    "RESNET_LR_MILESTONES": (60, 120, 160),
    "RESNET_LEARNING_RATES": (0.1, 0.02, 0.004, 0.0008),
    "RESNET_LOSS": "cross_entropy",
    "RESNET_LABEL_SMOOTHING": 0.0,
    "RESNET_RANDOM_CROP_PADDING": 4,
    "RESNET_HORIZONTAL_FLIP_PROBABILITY": 0.5,
    "RESNET_NORMALIZATION":
        "per_dataset_training_split_channel_mean_std",
    "RESNET_TRAINING_NOISE": None,
    "RESNET_STRATIFIED_SPLIT": True,
    "RESNET_TEST_SPLIT": "official_test",
    "RESNET_CHECKPOINT_METRIC": "validation_accuracy",
    "RESNET_CHECKPOINT_MODE": "max",
    "RESNET_EVAL_AUGMENTATION": False,
    "RESNET_EVAL_BATCHNORM_MODE": "eval",
    "RESNET_DETERMINISTIC": True,
}


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_config(path, *, baseline_dataset=None):
    settings = runpy.run_path(str(path))
    if baseline_dataset is None:
        supplied = {key: value for key, value in settings.items() if key.startswith("RESNET_")}
    else:
        baseline = settings.get("backbone_baseline")
        if not callable(baseline):
            raise ValueError(f"{path} does not define a backbone baseline recipe.")
        supplied = baseline(baseline_dataset)
    config = dict(TRAINING_DEFAULTS)
    config.update(supplied)

    fixed_settings = dict(ARCHITECTURE_SETTINGS)
    for key in (
        "RESNET_OPTIMIZER",
        "RESNET_LR_SCHEDULER",
        "RESNET_LOSS",
        "RESNET_LABEL_SMOOTHING",
        "RESNET_NORMALIZATION",
        "RESNET_TRAINING_NOISE",
        "RESNET_STRATIFIED_SPLIT",
        "RESNET_TEST_SPLIT",
        "RESNET_CHECKPOINT_METRIC",
        "RESNET_CHECKPOINT_MODE",
        "RESNET_EVAL_AUGMENTATION",
        "RESNET_EVAL_BATCHNORM_MODE",
    ):
        fixed_settings[key] = TRAINING_DEFAULTS[key]

    for key, expected in fixed_settings.items():
        if key not in config or config[key] != expected:
            raise ValueError(
                f"{key}: this implementation requires {expected!r}; "
                f"received {config.get(key)!r}"
            )

    rates = list(config["RESNET_LEARNING_RATES"])
    milestones = list(config["RESNET_LR_MILESTONES"])
    if (
        not rates
        or len(rates) != len(milestones) + 1
        or milestones != sorted(set(milestones))
        or any(not isinstance(m, int) or m <= 0 for m in milestones)
        or any(not np.isfinite(r) or r <= 0 for r in rates)
    ):
        raise ValueError("Invalid learning rates or milestones.")

    # Learning-rate values determine the schedule directly.
    if "RESNET_LR_GAMMA" in supplied:
        gamma = float(supplied["RESNET_LR_GAMMA"])
        if not all(
            np.isclose(rates[i + 1], rates[i] * gamma)
            for i in range(len(rates) - 1)
        ):
            raise ValueError(
                "RESNET_LR_GAMMA conflicts with RESNET_LEARNING_RATES."
            )

    for key in (
        "RESNET_BATCH_SIZE",
        "RESNET_EPOCHS",
        "RESNET_TRAIN_SAMPLES",
        "RESNET_VALIDATION_SAMPLES",
    ):
        value = config[key]
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer.")

    flip_probability = config["RESNET_HORIZONTAL_FLIP_PROBABILITY"]
    if not 0 <= flip_probability <= 1:
        raise ValueError("Horizontal flip probability must be in [0, 1].")

    padding = config["RESNET_RANDOM_CROP_PADDING"]
    if not isinstance(padding, int) or padding < 0:
        raise ValueError("Crop padding must be a nonnegative integer.")

    if not config["RESNET_SEEDS"]:
        raise ValueError("RESNET_SEEDS cannot be empty.")

    return config


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    if training:
        model.train_backbone()
    else:
        model.eval()

    loss_sum = 0.0
    correct = 0
    samples = 0

    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite loss encountered.")

            if training:
                loss.backward()
                optimizer.step()

            count = targets.size(0)
            loss_sum += loss.item() * count
            correct += (
                logits.argmax(dim=1) == targets
            ).sum().item()
            samples += count

    if samples == 0:
        raise RuntimeError("Dataset split is empty.")

    return loss_sum / samples, correct / samples


def save_checkpoint(path, checkpoint):
    temporary_path = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def train_and_save():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--dataset", choices=("cifar10", "cifar100"), required=True
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--baseline-recipe", action="store_true",
        help="Use the original backbone recipe for the selected dataset.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir", type=Path,
        help="Output directory. Defaults to checkpoints/<dataset>/<model-name>/.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "directml"),
        default="auto",
    )
    args = parser.parse_args()

    if (
        not args.model_name or args.model_name in (".", "..")
        or any(c in args.model_name for c in '<>:"/\\|?*\n\r')
    ):
        parser.error("Use a filename-safe model name.")
    if args.workers < 0:
        parser.error("Workers cannot be negative.")

    config = load_config(args.config, baseline_dataset=args.dataset if args.baseline_recipe else None)
    seed = (
        args.seed
        if args.seed is not None
        else int(config["RESNET_SEEDS"][0])
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    deterministic = bool(config["RESNET_DETERMINISTIC"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name == "directml":
        import torch_directml
        device = torch_directml.device()
    elif device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if args.output_dir is None:
        output_dir = Path("checkpoints") / args.dataset / args.model_name
        model_stem = "backbone"
    else:
        output_dir = args.output_dir
        model_stem = args.model_name
    checkpoint_path = output_dir / f"{model_stem}.pt"
    history_path = output_dir / f"{model_stem}_history.json"
    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError(
            "This model name already exists. Choose a new model name."
        )
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)

    dataset_class = (
        datasets.CIFAR10
        if args.dataset == "cifar10"
        else datasets.CIFAR100
    )
    data_root = cifar_root(args.data_root, args.dataset)
    raw_dataset = dataset_class(
        root=str(data_root),
        train=True,
        download=args.download,
    )
    labels = np.asarray(raw_dataset.targets)
    train_size = config["RESNET_TRAIN_SAMPLES"]
    validation_size = config["RESNET_VALIDATION_SAMPLES"]
    if train_size + validation_size != len(raw_dataset):
        raise ValueError(
            "Training and validation sizes must sum to the "
            "official training-set size."
        )

    train_indices, validation_indices = train_test_split(
        np.arange(len(raw_dataset)),
        train_size=train_size,
        test_size=validation_size,
        random_state=int(config["RESNET_SPLIT_SEED"]),
        stratify=labels,
    )

    # Statistics come only from the clean training split.
    # Process chunks to avoid a large floating-point temporary array.
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for start in range(0, len(train_indices), 1000):
        indices = train_indices[start:start + 1000]
        pixels = raw_dataset.data[indices].astype(np.float64) / 255.0
        channel_sum += pixels.sum(axis=(0, 1, 2))
        channel_square_sum += (pixels * pixels).sum(axis=(0, 1, 2))
        pixel_count += pixels.shape[0] * pixels.shape[1] * pixels.shape[2]

    mean = channel_sum / pixel_count
    variance = channel_square_sum / pixel_count - mean * mean
    std = np.sqrt(np.maximum(variance, 0))
    del pixels
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid training-split normalization statistics.")

    train_steps = [
        transforms.RandomCrop(
            32, padding=config["RESNET_RANDOM_CROP_PADDING"]
        ),
        transforms.RandomHorizontalFlip(
            p=config["RESNET_HORIZONTAL_FLIP_PROBABILITY"]
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean.tolist(), std.tolist()),
    ]
    if config.get("RESNET_CUTOUT_ENABLED", False):
        train_steps.append(Cutout(config["RESNET_CUTOUT_LENGTH"], config["RESNET_CUTOUT_N_HOLES"]))
    train_transform = transforms.Compose(train_steps)
    validation_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean.tolist(), std.tolist()),
    ])

    training_dataset = dataset_class(
        root=str(data_root),
        train=True,
        download=False,
        transform=train_transform,
    )
    validation_dataset = dataset_class(
        root=str(data_root),
        train=True,
        download=False,
        transform=validation_transform,
    )

    generator = torch.Generator().manual_seed(seed)
    training_loader = DataLoader(
        Subset(training_dataset, train_indices.tolist()),
        batch_size=config["RESNET_BATCH_SIZE"],
        shuffle=True,
        generator=generator,
        worker_init_fn=seed_worker,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, validation_indices.tolist()),
        batch_size=config["RESNET_BATCH_SIZE"],
        shuffle=False,
        worker_init_fn=seed_worker,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    num_classes = 10 if args.dataset == "cifar10" else 100
    model = ResNet56(
        num_classes,
        pooling_mode=config["RESNET_TRAINING_POOLING_MODE"],
        exit_ids=config.get("RESNET_EXIT_LOCATIONS") or ALL_EXIT_IDS,
    ).to(device)
    model.train_backbone()

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(config["RESNET_LEARNING_RATES"][0]),
        momentum=float(config["RESNET_MOMENTUM"]),
        weight_decay=float(config["RESNET_WEIGHT_DECAY"]),
    )
    criterion = nn.CrossEntropyLoss()
    learning_rates = list(config["RESNET_LEARNING_RATES"])
    milestones = list(config["RESNET_LR_MILESTONES"])

    history = []
    best_accuracy = -1.0
    best_epoch = None
    best_state = None

    def checkpoint_payload():
        return {
            "model_name": args.model_name,
            "model_state_dict": best_state,
            "config": config,
            "dataset": args.dataset,
            "class_names": list(raw_dataset.classes),
            "normalization_mean": mean.tolist(),
            "normalization_std": std.tolist(),
            "seed": seed,
            "train_indices": train_indices.tolist(),
            "validation_indices": validation_indices.tolist(),
            "selected_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "training_history": history,
            "exit_heads_trained": False,
            "exit_ids": list(model.exit_ids),
            "shortcut_type": "option_a_subsample_zero_pad",
            "torch_version": str(torch.__version__),
        }

    print(f"Model: {args.model_name}", flush=True)
    print(f"Device: {device}", flush=True)
    print(
        f"Training/validation samples: {train_size}/{validation_size}",
        flush=True,
    )
    print("Intermediate exit heads remain untrained.", flush=True)

    for epoch in range(config["RESNET_EPOCHS"]):
        schedule_index = sum(epoch >= m for m in milestones)
        learning_rate = float(learning_rates[schedule_index])
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        train_loss, train_accuracy = run_epoch(
            model, training_loader, criterion, device, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, criterion, device
        )

        record = {
            "epoch": epoch + 1,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }
        history.append(record)
        history_path.write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            save_checkpoint(checkpoint_path, checkpoint_payload())

        print(
            f"Epoch {epoch + 1}/{config['RESNET_EPOCHS']} | "
            f"lr={learning_rate:g} | "
            f"train loss={train_loss:.4f} "
            f"accuracy={train_accuracy:.2%} | "
            f"val loss={validation_loss:.4f} "
            f"accuracy={validation_accuracy:.2%}",
            flush=True,
        )

    # Best validation weights, paired with complete training history.
    save_checkpoint(checkpoint_path, checkpoint_payload())
    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Selected epoch: {best_epoch}")
    print(f"Checkpoint saved: {checkpoint_path.resolve()}")


if __name__ == "__main__":
    train_and_save()