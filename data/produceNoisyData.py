"""Generate reproducible noisy CIFAR-10/CIFAR-100 evaluation image sets.

Run from the EarlyExitProject root:
    python data/produceNoisyData.py --dataset cifar10
    python data/produceNoisyData.py --dataset cifar100

Defaults generate clean, salt-and-pepper, Gaussian, speckle, and Poisson
at severities 0.05 through 1.00. Use --noise gaussian etc. to limit a run.
"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

NOISE_TYPES = ("salt_pepper", "gaussian", "speckle", "poisson")


def add_salt_and_pepper_noise(image, salt_prob, pepper_prob, rng):
    noisy = image.copy()
    h, w = image.shape[:2]
    random_values = rng.random((h, w))
    salt_mask = random_values < salt_prob
    pepper_mask = ((random_values >= salt_prob) &
                   (random_values < salt_prob + pepper_prob))
    noisy[salt_mask] = 255
    noisy[pepper_mask] = 0
    return noisy


def add_gaussian_noise(image, sigma, rng):
    """Zero-mean additive Gaussian noise; sigma in normalized [0, 1] units."""
    img = image.astype(np.float32) / 255.0
    noisy = img + rng.normal(0.0, sigma, img.shape)
    return np.rint(np.clip(noisy, 0.0, 1.0) * 255).astype(np.uint8)


def add_speckle_noise(image, sigma, rng):
    """Multiplicative Gaussian speckle: noisy = image * (1 + N(0,sigma^2))."""
    img = image.astype(np.float32) / 255.0
    noisy = img * (1.0 + rng.normal(0.0, sigma, img.shape))
    return np.rint(np.clip(noisy, 0.0, 1.0) * 255).astype(np.uint8)


def add_poisson_noise(image, severity, rng):
    """Shot noise with signal-dependent variance.

    A normalized pixel of intensity 0.5 has pre-clipping standard deviation
    approximately `severity`; photon_scale = 0.5 / severity**2.
    Other intensities have a different variance. This is not a globally fixed
    standard deviation and is not directly matched to Gaussian severity.
    """
    img = image.astype(np.float64) / 255.0
    photon_scale = 0.5 / severity**2
    noisy = rng.poisson(img * photon_scale) / photon_scale
    return np.rint(np.clip(noisy, 0.0, 1.0) * 255).astype(np.uint8)


def generate(dataset, selected_noise, output_root, seed, overwrite):
    loader = (tf.keras.datasets.cifar10 if dataset == "cifar10"
              else tf.keras.datasets.cifar100)
    (_, _), (x_test, y_test) = loader.load_data()
    dataset_root = output_root / dataset
    dataset_root.mkdir(parents=True, exist_ok=True)
    np.save(dataset_root / "test_labels.npy", y_test)

    # Save clean data once in the dataset-specific folder to avoid CIFAR-10/100 collisions.
    clean_dir = dataset_root / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(x_test):
        file_path = clean_dir / f"{i:05d}.png"
        if overwrite or not file_path.exists():
            tf.keras.utils.save_img(str(file_path), img)
    print(f"Saved {len(x_test)} clean {dataset} images to {clean_dir}", flush=True)

    for noise in selected_noise:
        for severity_percent in range(5, 101, 5):
            severity = severity_percent / 100.0
            directory = dataset_root / f"{noise}_{severity:.2f}"
            directory.mkdir(parents=True, exist_ok=True)
            # Independent seeded stream per type and level, deterministic across reruns.
            type_id = NOISE_TYPES.index(noise)
            rng = np.random.default_rng(np.random.SeedSequence(
                [seed, 10 if dataset == "cifar10" else 100,
                 type_id, severity_percent]
            ))
            for i, image in enumerate(x_test):
                if noise == "salt_pepper":
                    noisy = add_salt_and_pepper_noise(
                        image, severity / 2, severity / 2, rng)
                elif noise == "gaussian":
                    noisy = add_gaussian_noise(image, severity, rng)
                elif noise == "speckle":
                    noisy = add_speckle_noise(image, severity, rng)
                else:
                    noisy = add_poisson_noise(image, severity, rng)
                file_path = directory / f"{i:05d}.png"
                if overwrite or not file_path.exists():
                    tf.keras.utils.save_img(str(file_path), noisy)
            print(f"Generated {dataset}/{noise}_{severity:.2f}: {len(x_test)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"),
                        default="cifar10")
    parser.add_argument("--noise", nargs="+", choices=NOISE_TYPES,
                        default=list(NOISE_TYPES))
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate existing image files")
    args = parser.parse_args()
    generate(args.dataset, args.noise, args.output_root, args.seed, args.overwrite)
