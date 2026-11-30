"""Shared inputs for clean, official CIFAR-C, and generated PNG evaluations."""

import hashlib
import re
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from utils.cifar_paths import cifar_root


def add_data_arguments(parser):
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--corruption", help="Official CIFAR-C array name, e.g. gaussian_noise")
    source.add_argument("--png-condition", help="Generated condition, e.g. clean or gaussian_0.05")
    parser.add_argument("--severity", type=int, choices=range(1, 6), help="CIFAR-C severity")
    parser.add_argument("--exclude-test-duplicates", action="store_true",
                        help="Secondary comparison excluding exact matches to official training images")


def validate_data_arguments(parser, args):
    if (args.corruption is None) != (args.severity is None):
        parser.error("Use --corruption and --severity together.")
    if args.corruption is not None and not re.fullmatch(r"[a-z]+(?:_[a-z]+)*", args.corruption):
        parser.error("Expected a CIFAR-C corruption name such as gaussian_noise.")
    if args.corruption == "labels":
        parser.error("Expected an image corruption.")
    if args.png_condition is not None and args.png_condition != "clean":
        # Match the directory names written by produceNoisyData.py.
        conditions = {
            f"{noise}_{percent / 100:.2f}"
            for noise in ("salt_pepper", "gaussian", "speckle", "poisson")
            for percent in range(5, 101, 5)
        }
        if args.png_condition not in conditions:
            parser.error("Expected a generated PNG condition such as gaussian_0.05.")
    if (args.corruption or args.png_condition or args.exclude_test_duplicates) and args.split != "test":
        parser.error("These inputs use official test image IDs. Specify --split test.")


def condition_details(args, checkpoint_name, dataset_name):
    source, corruption, severity = "clean", None, None
    tag = args.split
    if args.corruption:
        source, corruption, severity = "cifar-c", args.corruption, args.severity
        tag += f"_cifar-c_{corruption}_{severity}"
    elif args.png_condition:
        source = "generated-png"
        if args.png_condition != "clean":
            corruption, value = args.png_condition.rsplit("_", 1)
            severity = float(value)
        tag += f"_png_{args.png_condition}"
    if args.exclude_test_duplicates:
        tag += "_exclude-test-duplicates"
    return tag, dict(dataset=dataset_name, checkpoint=checkpoint_name, split=args.split,
                     source=source, corruption=corruption, severity=severity,
                     exclude_test_duplicates=args.exclude_test_duplicates)


def check_batch_labels(labels, images):
    if labels.shape != (len(images),):
        raise ValueError(f"Expected one scalar label per image, received {tuple(labels.shape)}.")


class GeneratedPNGs(Dataset):
    def __init__(self, root, condition, targets, transform):
        labels = np.load(root / "test_labels.npy", allow_pickle=False)
        if labels.shape == (len(targets), 1):
            labels = labels[:, 0]
        if not np.array_equal(labels, targets):
            raise ValueError("PNG labels differ from the official test labels or order.")
        self.directory = root / condition
        expected = {f"{i:05d}.png" for i in range(len(targets))}
        if {p.name for p in self.directory.glob("*.png")} != expected:
            raise ValueError(f"Incomplete or unexpected PNG image IDs in {self.directory}.")
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        with Image.open(self.directory / f"{index:05d}.png") as image:
            if image.size != (32, 32) or image.mode != "RGB":
                raise ValueError(f"Expected a 32 x 32 RGB PNG for image {index}.")
            return self.transform(image), int(self.targets[index])


def load_cifar_c(root, dataset_name, corruption, severity, targets):
    folder = "CIFAR-10-C" if dataset_name == "cifar10" else "CIFAR-100-C"
    n = len(targets)
    block = slice((severity - 1) * n, severity * n)
    directory = root / folder
    if directory.is_dir():
        labels = np.load(directory / "labels.npy", mmap_mode="r")
        images = np.load(directory / f"{corruption}.npy", mmap_mode="r")
    else:
        # Read the downloaded archive directly without extracting a second dataset.
        with tarfile.open(root / f"{folder}.tar", "r:") as archive:
            def read_array(name):
                # NumPy needs a real file handle. In an uncompressed tar the
                # embedded NPY starts at the member's byte offset.
                member = archive.getmember(f"{folder}/{name}.npy")
                archive.fileobj.seek(member.offset_data)
                return np.load(archive.fileobj, allow_pickle=False)

            labels = read_array("labels")
            images = read_array(corruption)
    if labels.shape != (5 * n,) or not np.array_equal(labels[block], targets):
        raise ValueError("CIFAR-C severity labels differ from the official test labels or order.")
    if images.shape != (5 * n, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Expected five complete severity blocks of 32 x 32 RGB uint8 images.")
    return images[block].copy()


def make_loader(args, checkpoint, dataset_name, split, generator=None):
    dataset_class = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["normalization_mean"], checkpoint["normalization_std"]),
    ])
    data_root = cifar_root(args.data_root, dataset_name)
    dataset = dataset_class(root=str(data_root), train=split != "test", transform=transform)
    if checkpoint.get("class_names", dataset.classes) != dataset.classes:
        raise ValueError("Checkpoint class order differs from the dataset.")
    if split != "test":
        dataset = Subset(dataset, checkpoint[f"{split}_indices"])
    else:
        # Identify duplicates on original clean pixels before substituting noisy images.
        if args.exclude_test_duplicates:
            training = dataset_class(root=str(data_root), train=True)
            known = {hashlib.sha256(im.tobytes()).digest() for im in training.data}
            keep = [i for i, im in enumerate(dataset.data)
                    if hashlib.sha256(im.tobytes()).digest() not in known]
            del training
        if args.corruption:
            dataset.data = load_cifar_c(data_root, dataset_name, args.corruption,
                                        args.severity, dataset.targets)
        elif args.png_condition:
            png_root = data_root / "generated" if data_root != args.data_root else data_root / dataset_name
            dataset = GeneratedPNGs(png_root, args.png_condition, dataset.targets, transform)
        if args.exclude_test_duplicates:
            dataset = Subset(dataset, keep)
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                      shuffle=split == "train", generator=generator, pin_memory=args.device == "cuda")
