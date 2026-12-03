"""Evaluate the five existing stopping strategies at all 82 ResNet-56 exit sites."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from evaluations.compare_exit_strategies import DEFAULT_EPOCHS, conditions_for, prediction_batches
from evaluations.evaluation_data import make_loader
from evaluations.gaussian_sweep import CIFAR_C_CORRUPTIONS
from evaluations.report_82_exit_strategies import write_report
from evaluations.compare_82_exit_reports import baseline_folder, write_comparison
from models.resnet56 import ALL_EXIT_IDS, STAGE_EXIT_IDS
from models.train_exit_heads import VALIDATION_THRESHOLDS, source_version
from utils.cifar_paths import cifar_root
from utils.early_exit_experiment import (
    aggregated, collect_variant, make_policies, parameters, profiles_for, software_versions,
    source_versions,
)
from utils.early_exit_metrics import summarize
from utils.early_exit_strategies import Policy, select_exits
from utils.exit_compute import compute_profile
from utils.eval_model import load_model
from utils.experiment_refs import fit_references, reference_inputs, training_data
from utils.experiment_state import RunRecords, digest, directory_lock, file_digest, json_text
from utils.nn_device_search import NNDeviceSearch


PATIENCE = (2, 3, 4, 5, 6)


def two_site_control(arrays, profile):
    """Replay patience on only the trained stage-end heads from this same snapshot."""
    columns = [ALL_EXIT_IDS.index(name) for name in STAGE_EXIT_IDS]
    votes = arrays["head_predictions"][:, columns]
    stops = select_exits(Policy("patience", patience=2), votes).astype(np.uint8)
    predicted = np.column_stack((votes, arrays["final_predictions"]))
    row = summarize(arrays["labels"], predicted, stops, profile.costs, profile.total_baseline)
    arrays["two_site_control_exit_indices"] = stops
    return {"classification_positions": [*STAGE_EXIT_IDS, "final"], "patience": 2,
            "exit_counts": np.bincount(stops, minlength=3).tolist(), "metrics": row}


def hybrid_outcomes(arrays, stops):
    """Counts and accuracy conditional on why the image stopped. Empty groups have no accuracy."""
    heads = arrays["head_predictions"]
    final_index = heads.shape[1]
    predicted = np.column_stack((heads, arrays["final_predictions"]))[np.arange(len(stops)), stops]
    correct = predicted == arrays["labels"]
    fields = {}
    for name, mask in (("first_confidence", stops == 0),
                       ("later_agreement", (stops > 0) & (stops < final_index)),
                       ("full_depth", stops == final_index)):
        count = int(mask.sum())
        hits = int(correct[mask].sum())
        fields.update({f"{name}_count": count, f"{name}_correct": hits,
                       f"{name}_accuracy": hits / count if count else None})
    return fields


def score_condition(batches, base, hybrids, profiles, control_profile, references, search, args):
    arrays = collect_variant(batches, base, *references, args, nn_search=search)
    # Preserve the original hybrid's first-head check. Starting at head 2,
    # its first matching adjacent pair is exactly the patience=2 decision.
    selected = arrays["selected_exit_indices"]
    agreement = selected[base.index(Policy("patience", patience=2))]
    first_confidence = arrays["head_confidence"][:, 0]
    extra = [np.where(first_confidence >= p.threshold, 0, agreement) for p in hybrids]
    arrays["selected_exit_indices"] = np.concatenate((selected, np.stack(extra))).astype(np.uint8)
    policies = (*base, *hybrids)
    rows = aggregated(arrays, policies, profiles)
    positions = [*ALL_EXIT_IDS, "final"]
    details = {"classification_positions": positions, "array_policy_order": [asdict(p) for p in policies],
               "exit_counts_by_policy": []}
    # These accuracies use every image, including ones that a policy would route elsewhere.
    labels = arrays["labels"][:, None]
    details["accuracy_by_head"] = (arrays["head_predictions"] == labels).mean(axis=0).tolist()
    details["class_mean_accuracy_by_exit"] = (arrays["e2cm_predictions"] == labels).mean(axis=0).tolist()
    details["two_site_control"] = two_site_control(arrays, control_profile)
    previous = None
    for row, p, stops in zip(rows, policies, arrays["selected_exit_indices"], strict=True):
        if p.strategy == "patience":
            if np.any(stops < p.patience - 1) or (previous is not None and np.any(stops < previous)):
                raise ValueError("Longer agreement streak routed an image too early.")
            previous = stops
            early = np.flatnonzero(stops < len(ALL_EXIT_IDS))
            votes = arrays["head_predictions"][early, stops[early]]
            row["wrong_agreement_count"] = int(np.count_nonzero(votes != arrays["labels"][early]))
            row["wrong_agreement_fixed_by_final_count"] = row["final_only_correct_count"]
        if p.strategy == "hybrid":
            row.update(hybrid_outcomes(arrays, stops))
        counts = np.bincount(stops, minlength=len(positions))
        if len(counts) != len(positions) or counts[-1] != row["final_fallback_count"]:
            raise ValueError("Routed exit counts do not match the 82-head layout.")
        details["exit_counts_by_policy"].append(counts.tolist())
        row.update(strategy=p.strategy, strategy_hyperparameters=json_text(parameters(p)),
                   oracle_prediction_source="class_means" if p.strategy == "e2cm" else "heads")
    return arrays, rows, details


def evaluate(run, epoch, args, config, version):
    snapshot = run / "heads" / f"epoch_{epoch:03d}.pt"
    model, checkpoint, dataset, classes = load_model(snapshot, args.device)
    if (tuple(model.exit_ids) != ALL_EXIT_IDS or checkpoint.get("exit_head_epoch") != epoch
            or tuple(checkpoint.get("trained_exit_ids", ())) != ALL_EXIT_IDS
            or model.exit_head_architecture != "linear"):
        raise ValueError(f"Expected a trained 82-linear-head epoch snapshot: {snapshot}")
    base = make_policies(config, dataset, ("confidence", "patience", "e2cm", "nearest_neighbor"), len(ALL_EXIT_IDS))
    hybrids = [Policy("hybrid", threshold=t) for t in VALIDATION_THRESHOLDS]
    policies = (*base, *hybrids)
    snapshot_hash = file_digest(snapshot)
    spec = {
        "dataset": dataset, "epoch": epoch, "exit_ids": list(ALL_EXIT_IDS),
        "source_backbone_sha256": checkpoint["source_backbone"]["sha256"],
        "control_exit_ids": list(STAGE_EXIT_IDS),
        "checkpoint_sha256": snapshot_hash, "policies": [asdict(p) for p in policies],
        "hybrid": "confidence at head 1, then first consecutive pair predicting the same class",
        "device": args.device, "batch_size": args.batch_size, "software": software_versions(args.device),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "cuda": torch.version.cuda, "code": version["source_sha256"],
    }
    folder = run / "metrics" / f"epoch_{epoch:03d}_exit_strategies_all"
    manifest = folder / "manifest.json"
    if manifest.exists() and digest(json.loads(manifest.read_text())["specification"]) != digest(spec):
        folder = folder.with_name(f"{folder.name}_{digest(spec)[:12]}")
    profiles = profiles_for(model, policies, len(checkpoint["train_indices"]))
    control_profile = compute_profile(model, "patience", active_exit_ids=STAGE_EXIT_IDS)
    metadata = {"two_site_control_costs": control_profile.costs.tolist(),
                "specification": spec, "checkpoint": str(snapshot), "git_commit": version["git_commit"],
                "compute_profiles": {
                    f"{method}:{k}": {"costs": profile.costs.tolist(), "full_depth": profile.total_baseline,
                                      "convention": profile.convention}
                    for (method, k), profile in profiles.items()}}
    conditions = list(conditions_for(args.conditions, args.severities))
    if args.two_head_run:
        original, _ = baseline_folder(args.two_head_run, spec, metadata["compute_profiles"]["patience:None"])
        for name, level in conditions:
            key = name if level is None else f"{name}_{level}"
            if not (original / f"{key}.json").is_file() or not (original / "predictions" / f"{key}.npz").is_file():
                raise FileNotFoundError(f"Missing original two-head comparison data for {key} in {original}.")
    references = search = None
    with directory_lock(folder):
        records = RunRecords(folder, metadata, named_conditions=True)
        for number, (name, level) in enumerate(conditions, 1):
            key = name if level is None else f"{name}_{level}"
            split = "validation" if name == "validation" else "test"
            options = SimpleNamespace(**vars(args), corruption=name if level else None, severity=level,
                                      png_condition=None, exclude_test_duplicates=False)
            loader = make_loader(options, checkpoint, dataset, split)
            if split == "validation":
                ids = np.asarray(checkpoint["validation_indices"])
                official = loader.dataset.dataset
                pixels = official.data[ids]
            else:
                official = loader.dataset
                ids = np.arange(len(official))
                pixels = official.data
            if len(ids) != (5000 if split == "validation" else 10000):
                raise ValueError(f"Unexpected image count for {key}.")
            labels = np.asarray(official.targets, dtype="<i8")[ids]
            h = hashlib.sha256(np.ascontiguousarray(pixels))
            h.update(labels.tobytes())
            h.update(ids.astype("<i8").tobytes())
            progress = f"{dataset} epoch {epoch} [{number}/{len(conditions)}] {key}"
            if records.completed(dataset, key, h.hexdigest()):
                print(f"{progress} already complete", flush=True)
                continue
            if references is None:
                train, train_ids, _ = training_data(dataset, cifar_root(args.data_root, dataset), checkpoint)
                inputs = reference_inputs(
                    run / "metrics" / "exit_strategy_references", model, args.device, checkpoint, snapshot_hash,
                    train, train_ids, want_features=True, want_logits=True, batch_size=args.batch_size,
                    workers=args.workers, implementation=digest([spec["code"], spec["software"], spec["gpu"], args.batch_size]),
                )
                references = fit_references(*inputs, classes)
                del inputs, train
                if args.device == "cuda":
                    search = NNDeviceSearch(references[1], args.device)
            print(f"{progress} scoring all strategies", flush=True)
            batches = prediction_batches(model, loader, args.device, ids, want_features=True)
            arrays, rows, details = score_condition(batches, base, hybrids, profiles, control_profile, references, search, args)
            if not np.array_equal(ids, arrays["sample_indices"]) or not np.array_equal(labels, arrays["labels"]):
                raise ValueError("Official image ID or label order changed.")
            for row in rows:
                row.update(dataset=dataset, epoch=epoch, variant=key, split=split,
                           noise_type=name if level else "clean", noise_severity=level or 0)
            records.commit(dataset, key, h.hexdigest(), rows, arrays, details)
            print(f"{progress} saved", flush=True)
        records.export_summary()
        write_report(folder)
    print(f"Raw metrics: {folder}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, nargs="+", required=True,
                        help="82-head checkpoint run directories containing heads/epoch_NNN.pt.")
    parser.add_argument("--epochs", nargs="+", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--two-head-run", type=Path, help="Pair one dense run with this saved linear-MLP run in a cross-epoch report.")
    parser.add_argument("--conditions", nargs="+", default=["validation"],
                        choices=("all", "validation", "clean", *CIFAR_C_CORRUPTIONS))
    parser.add_argument("--severities", nargs="+", type=int, choices=range(1, 6), default=range(1, 6))
    parser.add_argument("--config", type=Path, default=Path("config/config.txt"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.set_defaults(nn_query_chunk=128, nn_reference_chunk=49152)
    args = parser.parse_args()
    if args.two_head_run and len(args.run_dir) != 1:
        parser.error("--two-head-run pairs with exactly one --run-dir.")
    if args.workers < 0 or args.batch_size < 1 or min(args.epochs) < 1:
        parser.error("Use positive epochs and batch size and nonnegative workers.")
    if "all" in args.conditions and args.conditions != ["all"]:
        parser.error("Use --conditions all alone.")
    args.conditions = (("validation", "clean", *CIFAR_C_CORRUPTIONS) if args.conditions == ["all"]
                       else tuple(dict.fromkeys(args.conditions)))
    args.severities = tuple(dict.fromkeys(args.severities))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    config = dict(runpy.run_path(str(args.config)), RESNET_EVAL_CONFIDENCE_THRESHOLDS=VALIDATION_THRESHOLDS,
                  RESNET_EVAL_PATIENCE_VALUES=PATIENCE)
    version = source_version()
    version["source_sha256"].update(source_versions())
    root = Path(__file__).resolve().parents[1]
    for name in ("evaluations/compare_82_exit_strategies.py", "evaluations/compare_exit_strategies.py",
                 "evaluations/gaussian_sweep.py"):
        version["source_sha256"][name] = file_digest(root / name)
    folders = []
    with threadpool_limits(limits=1, user_api="blas"):
        for epoch in dict.fromkeys(args.epochs):
            for run in dict.fromkeys(args.run_dir):
                folders.append(evaluate(run, epoch, args, config, version))
    if args.two_head_run:
        write_comparison(folders, args.two_head_run)


if __name__ == "__main__":
    main()
