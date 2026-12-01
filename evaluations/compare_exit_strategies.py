"""Replay two-exit strategies on clean validation, clean test, and official CIFAR-C."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version as package_version
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluations.compute_metrics import EXIT_BLOCKS, estimate_path_costs, score_threshold
from evaluations.evaluation_data import make_loader
from evaluations.gaussian_sweep import CIFAR_C_CORRUPTIONS
from evaluations.oracleMetrics import score_oracle
from models.train_exit_heads import VALIDATION_THRESHOLDS, source_version
from utils.cifar_paths import cifar_root
from utils.early_exit_experiment import (
    aggregated, collect_variant, make_policies, parameters, profiles_for, software_versions,
    source_versions,
)
from utils.early_exit_strategies import Policy
from utils.eval_model import load_model
from utils.experiment_refs import collect_batch, fit_references, reference_inputs, training_data
from utils.experiment_state import RunRecords, digest, directory_lock, file_digest, json_text
from utils.nn_device_search import NNDeviceSearch


CORE = ("confidence", "patience", "hybrid")
METHODS = (*CORE, "e2cm", "nearest_neighbor")
DEFAULT_EPOCHS = (20, 40, 60, 80, 100)


def policies_for(config, dataset, methods):
    # The archived sweep includes 0.75, which is absent from the older strategy config.
    config = dict(config, RESNET_EVAL_CONFIDENCE_THRESHOLDS=VALIDATION_THRESHOLDS,
                  RESNET_EVAL_PATIENCE_VALUES=[2])
    policies = []
    for method in methods:
        if method == "hybrid":
            policies.extend(Policy("hybrid", threshold=t) for t in VALIDATION_THRESHOLDS)
        else:
            policies.extend(make_policies(config, dataset, [method], len(EXIT_BLOCKS)))
    return policies


def conditions_for(names, severities):
    for name in names:
        if name in ("validation", "clean"):
            yield name, None
        else:
            for level in severities:
                yield name, level


def prediction_batches(model, loader, device, ids, want_features):
    offset = 0
    for images, labels in loader:
        stop = offset + len(labels)
        sample_ids = torch.as_tensor(ids[offset:stop])
        batch = collect_batch(model, device, (images, labels, sample_ids),
                              want_features=want_features, want_logits=True)
        # Match the archived evaluator even if distinct logits round to equal softmax scores.
        batch.choices = batch.logits.argmax(axis=-1)
        yield batch
        offset = stop
    if offset != len(ids):
        raise ValueError("Incomplete evaluation split.")


def archived_metrics(arrays, costs):
    """Use the original scorer and FLOP convention for a literal baseline replay."""
    classes = np.column_stack((arrays["head_predictions"], arrays["final_predictions"]))
    correct = torch.from_numpy(classes == arrays["labels"][:, None])
    confidence = torch.from_numpy(arrays["head_confidence"])
    return {
        "threshold_metrics": [score_threshold(correct, confidence, t, *costs)
                              for t in VALIDATION_THRESHOLDS],
        "oracle": score_oracle(correct, *costs),
    }


def verify_baseline(run, epoch, key, checkpoint_hash, replay):
    metrics = run / "metrics"
    if key == "validation":
        expected = []
        for entry in replay["threshold_metrics"]:
            path = metrics / f"two_exits_validation_threshold_{entry['threshold']}_metrics.json"
            history = json.loads(path.read_text())
            row = next(row for row in history["epochs"] if row["epoch"] == epoch)
            expected.append({k: history[k] if k == "threshold" else row[k] for k in entry})
        oracle_path = metrics / "two_exits_validation_oracle_metrics.json"
        history = json.loads(oracle_path.read_text())
        row = next(row for row in history["epochs"] if row["epoch"] == epoch)
        oracle = {k: row[k] for k in replay["oracle"]}
    else:
        path = metrics / f"epoch_{epoch:03d}_cifar_c_test" / f"{key}.json"
        old = json.loads(path.read_text())
        if old["evaluation"]["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"Saved baseline references different weights: {path}")
        expected, oracle = old["threshold_metrics"], old["oracle"]
    if replay != {"threshold_metrics": expected, "oracle": oracle}:
        raise ValueError(f"Confidence or oracle metrics differ from the saved {key} baseline "
                         f"for {run.name} epoch {epoch}.")


def condition_report(model, loader, ids, device, policies, profiles, references, search, args, costs):
    centroids, nearest = references
    batches = prediction_batches(model, loader, device, ids, centroids is not None)
    arrays = collect_variant(batches, policies, centroids, nearest, args, nn_search=search)
    if not np.array_equal(arrays["sample_indices"], ids):
        raise ValueError("Prediction rows do not match the official image IDs.")
    first, second = arrays["head_predictions"].T
    labels, final = arrays["labels"], arrays["final_predictions"]
    wrong_agreement = (first == second) & (second != labels)
    fixed = int((wrong_agreement & (final == labels)).sum())
    wrong = int(wrong_agreement.sum())
    details = {
        "head_agreement_count": int((first == second).sum()),
        "wrong_agreement_count": wrong,
        "wrong_agreement_fixed_by_final_count": fixed,
        "fraction_of_wrong_agreements_fixed_by_final": fixed / wrong if wrong else None,
        "array_policy_order": [asdict(p) for p in policies],
        "classification_positions": [*model.exit_ids, "final"],
    }
    summaries = aggregated(arrays, policies, profiles)
    if any(p.strategy == "confidence" for p in policies):
        details["confidence_baseline"] = archived_metrics(arrays, costs)
    for policy, summary, chosen in zip(policies, summaries, arrays["selected_exit_indices"]):
        counts = np.bincount(chosen, minlength=3)
        summary.update(strategy=policy.strategy, strategy_hyperparameters=json_text(parameters(policy)),
                       exit1_count=int(counts[0]), exit2_count=int(counts[1]), final_count=int(counts[2]),
                       oracle_prediction_source="class_means" if policy.strategy == "e2cm" else "heads")
        if policy.strategy == "patience":
            summary.update(wrong_agreement_count=wrong, wrong_agreement_fixed_by_final_count=fixed,
                           fraction_of_wrong_agreements_fixed_by_final=fixed / wrong if wrong else None)
        # The historical path-only FLOPs are comparable across the three head-based rules.
        # E2CM and NN require different predictors/search, accounted for in mean_compute_cost.
        if policy.strategy in CORE:
            path_flops = sum(cost * int(n) for cost, n in zip(costs[1], counts)) / len(chosen)
            summary["estimated_average_path_flops"] = path_flops
            summary["estimated_path_savings_fraction"] = 1 - path_flops / costs[0]
        if policy.strategy == "confidence":
            old = next(row for row in details["confidence_baseline"]["threshold_metrics"]
                       if row["threshold"] == policy.threshold)
            old_counts = [old["exits"][name]["count"] for name in (*model.exit_ids, "final")]
            if (counts.tolist() != old_counts or summary["accuracy"] != old["policy_accuracy"]
                    or summary["estimated_average_path_flops"] != old["estimated_average_policy_flops"]):
                raise ValueError("Strategy routing disagrees with the original confidence scorer.")
    return arrays, summaries, details


def evaluate(args, dataset, epoch, config, version):
    display = "cifar-10" if dataset == "cifar10" else "cifar-100"
    run = args.checkpoint_root / dataset / f"{display}-final-linear-mlp-heads"
    snapshot = run / "heads" / f"epoch_{epoch:03d}.pt"
    model, checkpoint, actual, classes = load_model(snapshot, args.device)
    sites = list(EXIT_BLOCKS.values())
    if (actual != dataset or checkpoint.get("exit_head_epoch") != epoch or model.exit_ids != sites
            or checkpoint.get("trained_exit_ids") != sites):
        raise ValueError(f"Expected the trained stage-1 and stage-2 heads for {dataset} epoch {epoch}.")
    policies = policies_for(config, dataset, args.strategies)
    checkpoint_hash = file_digest(snapshot)
    spec = {
        "dataset": dataset, "epoch": epoch, "checkpoint_sha256": checkpoint_hash,
        "policies": [asdict(p) for p in policies], "batch_size": args.batch_size,
        "device": args.device, "software": software_versions(args.device),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "cuda_build": torch.version.cuda, "fvcore": package_version("fvcore"),
        "code": version["source_sha256"],
    }
    if args.output_dir is None:
        # Match the neighboring epoch_020_cifar_c_test folders in this trained run.
        folder = f"epoch_{epoch:03d}_exit_strategies"
        methods = set(args.strategies)
        if methods != set(CORE):
            suffix = "all" if methods == set(METHODS) else "_".join(sorted(methods))
            folder += f"_{suffix}"
        destination = run / "metrics" / folder
        manifest = destination / "manifest.json"
        if manifest.exists() and digest(json.loads(manifest.read_text())["specification"]) != digest(spec):
            destination = destination.with_name(f"{folder}_{digest(spec)[:12]}")
        references = run / "metrics" / "exit_strategy_references"
    else:
        destination = args.output_dir / dataset / f"epoch_{epoch:03d}_{digest(spec)[:12]}"
        references = args.output_dir / "references"
    profiles = profiles_for(model, policies, len(checkpoint["train_indices"]))
    costs = estimate_path_costs(model, args.device)
    metadata = {
        "specification": spec, "checkpoint": str(snapshot), "git_commit": version["git_commit"],
        "historical_full_depth_flops": costs[0], "historical_path_flops": costs[1],
        "compute_profiles": {
            f"{name}:{k}": {"convention": profile.convention, "cumulative_costs": profile.costs.tolist(),
                            "full_depth_cost": profile.total_baseline}
            for (name, k), profile in profiles.items()
        },
    }
    centroids = nearest = search = None
    want_features, want_logits = "e2cm" in args.strategies, "nearest_neighbor" in args.strategies
    conditions = list(conditions_for(args.conditions, args.severities))
    with directory_lock(destination):
        records = RunRecords(destination, metadata, named_conditions=args.output_dir is None)
        for i, (name, level) in enumerate(conditions, 1):
            key = name if level is None else f"{name}_{level}"
            split = "validation" if name == "validation" else "test"
            data_args = SimpleNamespace(**vars(args), corruption=name if level else None,
                                        severity=level, png_condition=None, exclude_test_duplicates=False)
            loader = make_loader(data_args, checkpoint, dataset, split)
            if split == "validation":
                ids = np.asarray(checkpoint["validation_indices"])
                official = loader.dataset.dataset
            else:
                official = loader.dataset
                ids = np.arange(len(official))
                if len(ids) != 10000:
                    raise ValueError("Expected all 10,000 official test images.")
            # Hash the actual pixels, label order, and evaluated IDs before reusing a condition.
            pixels = official.data[ids] if split == "validation" else official.data
            identity = hashlib.sha256(np.ascontiguousarray(pixels))
            del pixels
            labels = np.asarray(official.targets, dtype="<i8")[ids]
            identity.update(labels.tobytes())
            identity.update(ids.astype("<i8").tobytes())
            input_hash = identity.hexdigest()
            progress = f"{dataset} epoch {epoch} [{i}/{len(conditions)}] {key}"
            if records.completed(dataset, key, input_hash):
                if args.verify_baseline:
                    record_path, _ = records.record_paths(dataset, key)
                    replay = json.loads(record_path.read_text())["details"]["confidence_baseline"]
                    verify_baseline(run, epoch, key, checkpoint_hash, replay)
                print(f"{progress} already complete", flush=True)
                continue
            if (want_features or want_logits) and centroids is None and nearest is None:
                train, train_ids, _ = training_data(dataset, cifar_root(args.data_root, dataset), checkpoint)
                inputs = reference_inputs(
                    references, model, args.device, checkpoint, checkpoint_hash,
                    train, train_ids, want_features=want_features, want_logits=want_logits,
                    batch_size=args.batch_size, workers=args.workers,
                    implementation=digest([spec["code"], spec["software"], spec["gpu"], args.batch_size]),
                )
                centroids, nearest = fit_references(*inputs, classes)
                if nearest is not None and args.device == "cuda":
                    search = NNDeviceSearch(nearest, args.device)
                del inputs, train
            arrays, rows, details = condition_report(
                model, loader, ids, args.device, policies, profiles, (centroids, nearest),
                search, args, costs,
            )
            if not np.array_equal(arrays["labels"], labels):
                raise ValueError("Evaluation labels differ from the stored official order.")
            if args.verify_baseline:
                verify_baseline(run, epoch, key, checkpoint_hash, details["confidence_baseline"])
            for row in rows:
                row.update(dataset=dataset, epoch=epoch, variant=key, split=split,
                           noise_type=name if level else "clean", noise_severity=level or 0)
            records.commit(dataset, key, input_hash, rows, arrays, details)
            print(f"{progress} saved", flush=True)
        records.export_summary()
    print(f"Results: {destination / 'summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("cifar10", "cifar100"),
                        default=["cifar10", "cifar100"])
    parser.add_argument("--epochs", type=int, nargs="+", default=DEFAULT_EPOCHS)
    parser.add_argument("--strategies", nargs="+", choices=("all", *METHODS), default=CORE)
    parser.add_argument("--conditions", nargs="+", choices=("all", "validation", "clean", *CIFAR_C_CORRUPTIONS),
                        default=["all"], help="all = clean validation, clean test and 19 CIFAR-C corruptions")
    parser.add_argument("--severities", nargs="+", type=int, choices=range(1, 6), default=range(1, 6))
    parser.add_argument("--verify-baseline", action="store_true",
                        help="Require exact agreement with the saved confidence and oracle reports.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--config", type=Path, default=Path("config/config.txt"))
    parser.add_argument("--output-dir", type=Path,
                        help="Optional external output root. Defaults to metrics/ in each checkpoint run.")
    # Passed to the existing exact nearest-neighbor implementation.
    parser.set_defaults(nn_query_chunk=128, nn_reference_chunk=49152)
    args = parser.parse_args()
    if min(args.epochs) < 1 or args.workers < 0 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive and workers nonnegative.")
    for key, choices in (("strategies", METHODS), ("conditions", ("validation", "clean", *CIFAR_C_CORRUPTIONS))):
        values = getattr(args, key)
        if "all" in values and len(values) != 1:
            parser.error(f"Use 'all' alone for --{key}.")
        setattr(args, key, choices if "all" in values else tuple(dict.fromkeys(values)))
    if args.verify_baseline and "confidence" not in args.strategies:
        parser.error("--verify-baseline requires the confidence strategy.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use the GPU environment or pass --device cpu.")
    config = runpy.run_path(str(args.config))
    version = source_version()
    version["source_sha256"].update(source_versions())
    root = Path(__file__).resolve().parents[1]
    for name in ("evaluations/compare_exit_strategies.py", "evaluations/gaussian_sweep.py",
                 "utils/experiment_eval_cache.py"):
        version["source_sha256"][name] = file_digest(root / name)
    with threadpool_limits(limits=1, user_api="blas"):
        for epoch in dict.fromkeys(args.epochs):
            for dataset in dict.fromkeys(args.datasets):
                evaluate(args, dataset, epoch, config, version)


if __name__ == "__main__":
    main()
