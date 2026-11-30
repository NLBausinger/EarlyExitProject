"""Generate reproducible noisy CIFAR-10/CIFAR-100 evaluation image sets.

Run from the EarlyExitProject root:
    python data/produceNoisyData.py --dataset cifar10
    python data/produceNoisyData.py --dataset cifar100

Defaults generate clean, salt-and-pepper, Gaussian, speckle, and Poisson
at severities 0.05 through 1.00. Use --noise gaussian etc. to limit a run.
Use --workers to set the number of parallel processes. For a different seed,
choose a fresh output root or use --overwrite.
"""

import argparse
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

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


def write_condition(images, directory, noise, severity_percent, seed_parts, overwrite):
    directory.mkdir(parents=True, exist_ok=True)
    if noise is not None:
        severity = severity_percent / 100.0
        rng = np.random.default_rng(np.random.SeedSequence(seed_parts))

    for i, image in enumerate(images):
        # Advance the same random stream even when an existing PNG is skipped.
        if noise == "salt_pepper":
            image = add_salt_and_pepper_noise(image, severity / 2, severity / 2, rng)
        elif noise == "gaussian":
            image = add_gaussian_noise(image, severity, rng)
        elif noise == "speckle":
            image = add_speckle_noise(image, severity, rng)
        elif noise == "poisson":
            image = add_poisson_noise(image, severity, rng)

        file_path = directory / f"{i:05d}.png"
        if overwrite or not file_path.exists():
            # Publish only complete PNGs so interrupted runs can safely resume.
            temporary_path = directory / f".{i:05d}.{os.getpid()}.tmp"
            try:
                Image.fromarray(image).save(temporary_path, format="PNG", compress_level=1)
                temporary_path.replace(file_path)
            except BaseException:
                temporary_path.unlink(missing_ok=True)
                raise

    return noise, f"Generated {directory.parent.name}/{directory.name}: {len(images)} images"


def init_worker(images):
    # Each process receives the test images once and reuses them for its jobs.
    global worker_images
    worker_images = images


def write_worker_condition(job):
    return write_condition(worker_images, *job)


def report_progress(dataset, results, total):
    print(f"{dataset}: 0/{total} noise levels complete", flush=True)
    completed = 0
    for noise, message in results:
        if noise is None:
            print(message, flush=True)
            continue
        completed += 1
        filled = completed * 20 // total
        bar = "#" * filled + "-" * (20 - filled)
        print(f"[{bar}] {completed}/{total} {message}", flush=True)


def generate(dataset, selected_noise, output_root, seed, overwrite, workers=1):
    # Only the parent needs TensorFlow to load the official CIFAR test data.
    import tensorflow as tf

    loader = (tf.keras.datasets.cifar10 if dataset == "cifar10"
              else tf.keras.datasets.cifar100)
    (_, _), (x_test, y_test) = loader.load_data()
    # Use the organized folder when running inside a project with grouped data.
    organized = output_root / "datasets" / dataset
    dataset_root = organized / "generated" if organized.is_dir() else output_root / dataset
    dataset_root.mkdir(parents=True, exist_ok=True)
    np.save(dataset_root / "test_labels.npy", y_test)

    jobs = []
    dataset_id = 10 if dataset == "cifar10" else 100
    for noise in dict.fromkeys(selected_noise):
        type_id = NOISE_TYPES.index(noise)
        for severity_percent in range(5, 101, 5):
            directory = dataset_root / f"{noise}_{severity_percent / 100:.2f}"
            # A condition's seed is independent of which worker runs it.
            seed_parts = [seed, dataset_id, type_id, severity_percent]
            jobs.append((directory, noise, severity_percent, seed_parts, overwrite))

    total = len(jobs)
    # Save clean images as a separate job outside the noise-level count.
    jobs.insert(0, (dataset_root / "clean", None, 0, None, overwrite))

    if workers == 1:
        results = (write_condition(x_test, *job) for job in jobs)
        report_progress(dataset, results, total)
    else:
        # Start fresh processes so workers do not inherit TensorFlow threads.
        with get_context("spawn").Pool(
            min(workers, len(jobs)), initializer=init_worker, initargs=(x_test,)
        ) as pool:
            results = pool.imap_unordered(write_worker_condition, jobs)
            report_progress(dataset, results, total)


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
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="Parallel generation processes (default: up to 8)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    generate(
        args.dataset, args.noise, args.output_root, args.seed, args.overwrite,
        workers=args.workers,
    )
