"""Audit saved experiment records and extract the dense primary snapshot. No inference."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import torch

from evaluations.compare_82_exit_strategies import PATIENCE
from evaluations.compare_exit_strategies import DEFAULT_EPOCHS
from evaluations.gaussian_sweep import CIFAR_C_CORRUPTIONS
from evaluations.report_four_noise import CONDITIONS, DATASETS, condition_key, policy_key
from models.resnet56 import ALL_EXIT_IDS, STAGE_EXIT_IDS
from models.train_exit_heads import VALIDATION_THRESHOLDS
from utils.early_exit_metrics import oracle_exits, summarize
from utils.exit_compute import CONVENTION
from utils.experiment_state import digest, file_digest

KEYS = [condition_key(n, s) for n, s in CONDITIONS]
METHODS = ("confidence", "nearest_neighbor", "e2cm", "patience", "hybrid")
DENSE = "82 linear heads"
MIXED = "two intermediate heads (linear, MLP)"
CONTROL = "two linear heads from dense snapshot (28, 55)"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_grid(config, ds, dense):
    return {policy_key(method, {"threshold": v}) for method in ("confidence", "hybrid")
            for v in VALIDATION_THRESHOLDS} | {
        policy_key("patience", {"patience": p}) for p in (PATIENCE if dense else [2])} | {
        policy_key("e2cm", {"threshold": v}) for v in config["RESNET_EVAL_E2CM_THRESHOLDS"][ds]} | {
        policy_key("nearest_neighbor", {"k": k, "threshold": t})
        for k in config["RESNET_EVAL_NN_NEIGHBORS"][ds] for t in config["RESNET_EVAL_NN_AGREEMENT_THRESHOLDS"]}


def compatible_folder(run, epoch, ds, dense, backbone_hash, expected, explicit):
    snap = run / "heads" / f"epoch_{epoch:03d}.pt"
    if not snap.is_file():
        return None, None, snap, None
    snapshot_hash = file_digest(snap)
    candidates = []
    for path in sorted((run / "metrics").glob(f"epoch_{epoch:03d}_exit_strategies_all*")):
        if (run.resolve(), epoch) in explicit and path.resolve() != explicit[run.resolve(), epoch]:
            continue
        if not (path/"manifest.json").exists():
            continue
        manifest = json.loads((path/"manifest.json").read_text())
        spec = manifest["specification"]
        grid = {policy_key(p["strategy"], p) for p in spec["policies"]}
        if ((spec["dataset"], spec["epoch"], spec["checkpoint_sha256"]) != (ds, epoch, snapshot_hash)
                or grid != expected or len(grid) != len(spec["policies"])):
            continue
        if dense and (tuple(spec.get("exit_ids", ())) != ALL_EXIT_IDS
                      or spec.get("source_backbone_sha256") != backbone_hash):
            continue
        if not all(p["convention"].startswith(CONVENTION) for p in manifest["compute_profiles"].values()):
            continue
        candidates.append((path, manifest))
    if len(candidates) > 1:
        raise ValueError(f"Multiple compatible evaluations for {snap}; select one with --metrics-dir.")
    if not candidates:
        return None, None, snap, snapshot_hash
    weights = torch.load(snap, map_location="cpu", weights_only=True)
    require(weights["epoch"] == epoch and tuple(weights["exit_heads"]) == (ALL_EXIT_IDS if dense else STAGE_EXIT_IDS)
            and weights["exit_head_architecture"] == ("linear" if dense else "linear-mlp"),
            f"Snapshot head layout mismatch: {snap}")
    require(file_digest(snap.parent / weights["base_checkpoint"]) == weights["base_sha256"],
            f"Snapshot backbone mismatch: {snap}")
    if not dense:
        require(weights["base_sha256"] == backbone_hash, f"Mixed backbone mismatch: {snap}")
    folder, manifest = candidates[0]
    return folder, manifest, snap, snapshot_hash


def optional_summary(folder):
    if not (folder/"summary.csv").is_file():
        return {}
    summary = pd.read_csv(folder/"summary.csv")
    return {(r.variant, policy_key(r.strategy, json.loads(r.strategy_hyperparameters))):
            (r.accuracy, r.compute_savings) for r in summary.itertuples()}


def extract_points(record, npz, manifest, metadata):
    labels = npz["labels"]
    final = npz["final_predictions"]
    stops = npz["selected_exit_indices"]
    trained = np.column_stack((npz["head_predictions"], final))
    centroid = np.column_stack((npz["e2cm_predictions"], final))
    matrices = {"heads": trained, "class_means": centroid}
    earliest = {k: oracle_exits(labels, v) for k, v in matrices.items()}
    correct_intermediate = {k: (v[:, :-1] == labels[:, None]).any(axis=1) for k, v in matrices.items()}
    points = []
    for row, policy, chosen in zip(record["rows"], record["details"]["array_policy_order"], stops, strict=True):
        method = policy["strategy"]
        params = json.loads(row["strategy_hyperparameters"])
        require(policy_key(method, policy) == policy_key(row["strategy"], params), "Prediction row order differs")
        source = "class_means" if method == "e2cm" else "heads"
        require(row["oracle_prediction_source"] == source, "Oracle prediction source differs")
        profile = manifest["compute_profiles"][f"{method}:{policy['k']}"]
        baseline = profile["full_depth"]
        summary = summarize(labels, matrices[source], chosen, profile["costs"], baseline, oracle=earliest[source])
        for k, value in summary.items():
            require((value is None and row[k] is None) or
                    (value is not None and row[k] is not None and np.isclose(value, row[k], rtol=1e-12, atol=1e-12)),
                    f"{metadata['source_file']}: {method} {params} disagrees on {k}")
        fallback = chosen == trained.shape[1]-1
        early = ~fallback
        correct = matrices[source][np.arange(len(labels)), chosen] == labels
        missed = int((fallback & correct_intermediate[source]).sum())
        point = dict(**metadata, strategy=method, threshold=policy["threshold"], patience=policy["patience"],
                     k=policy["k"], sample_count=len(labels), accuracy_pct=100*row["accuracy"],
                     full_depth_accuracy_pct=100*row["final_classifier_accuracy"],
                     accuracy_delta_pp=100*row["accuracy_difference"],
                     compute_saved_pct=100*row["compute_savings"], compute_convention=profile["convention"],
                     full_depth_operations=baseline, mean_policy_operations=row["mean_compute_cost"],
                     early_exit_rate_pct=100*early.mean(), full_depth_rate_pct=100*fallback.mean(),
                     early_exit_count=int(early.sum()), full_depth_count=int(fallback.sum()),
                     wrong_early_exit_count=int((early & ~correct).sum()),
                     fallback_with_correct_intermediate_count=missed,
                     fallback_without_correct_intermediate_count=int(fallback.sum())-missed,
                     oracle_source=source, oracle_accuracy_pct=100*row["oracle_accuracy"],
                     oracle_compute_saved_pct=100*row["oracle_compute_savings"])
        for k in ("underthinking_count", "soft_overthinking_count", "hard_overthinking_count"):
            point[k] = row[k]
        for group in ("first_confidence", "later_agreement", "full_depth"):
            if method == "hybrid":
                mask = {"first_confidence": chosen == 0, "later_agreement": early & (chosen > 0),
                        "full_depth": fallback}[group]
                require(int(mask.sum()) == row[group+"_count"] and int((correct & mask).sum()) == row[group+"_correct"],
                        "Hybrid outcome groups disagree")
            point["hybrid_"+group+"_count"] = row.get(group+"_count") if method == "hybrid" else None
            point["hybrid_"+group+"_correct"] = row.get(group+"_correct") if method == "hybrid" else None
            value = row.get(group+"_accuracy") if method == "hybrid" else None
            point["hybrid_"+group+"_accuracy_pct"] = 100*value if value is not None else None
        points.append(point)
    return points


def extract(epoch, explicit_dirs=(), verify_images=False):
    """Inventory all five snapshots, verify paired populations, and expand only the requested dense epoch."""
    config = runpy.run_path("config/config.txt")
    explicit = {}
    for path in explicit_dirs:
        spec = json.loads((path/"manifest.json").read_text())["specification"]
        key = path.parent.parent.resolve(), spec["epoch"]
        require(key not in explicit, f"Two --metrics-dir values for {key}")
        explicit[key] = path.resolve()
    all_points, inventory = [], []
    for ds, label in DATASETS.items():
        root = Path("checkpoints") / ds
        backbone = root / f"{label.lower()}-final-backbone/backbone.pt"
        backbone_hash = file_digest(backbone)
        identities, target_labels = official_identities(ds) if verify_images else ({}, None)
        full_costs = set()
        peers = {}
        for dense in (True, False):
            arch = DENSE if dense else MIXED
            run = root / f"{label.lower()}-final-{'82-linear' if dense else 'linear-mlp'}-heads"
            if dense:
                expanded = torch.load(run/"backbone.pt", map_location="cpu", weights_only=True)
                require(expanded["source_backbone"]["sha256"] == backbone_hash, f"Wrong source backbone: {run}")
            grid = expected_grid(config, ds, dense)
            for e in DEFAULT_EPOCHS:
                folder, manifest, snap, snap_hash = compatible_folder(run, e, ds, dense, backbone_hash, grid, explicit)
                if manifest:
                    full_costs.update(p.get("full_depth", p.get("full_depth_cost"))
                                      for p in manifest["compute_profiles"].values())
                    require(len(full_costs) == 1 and next(iter(full_costs)) > 0,
                            f"Incompatible full-depth cost across models or epochs: {folder}")
                seen = defaultdict(set)
                source = str(folder) if folder else ""
                summary = optional_summary(folder) if folder and e == epoch else {}
                files = {p.stem for p in folder.glob("*.json") if p.name != "manifest.json"
                         and (folder/"predictions"/(p.stem+".npz")).exists()} if folder else set()
                for noise, level in CONDITIONS:
                    key = condition_key(noise, level)
                    if key not in files:
                        continue
                    path = folder/(key+".json")
                    record = json.loads(path.read_text())
                    require((record["dataset"], record["variant"]) == (ds, key), f"Wrong condition in {path}")
                    order = [*(ALL_EXIT_IDS if dense else STAGE_EXIT_IDS), "final"]
                    require(record["details"]["classification_positions"] == order, f"Unexpected sites in {path}")
                    valid = set()
                    for r in record["rows"]:
                        policy = policy_key(r["strategy"], json.loads(r["strategy_hyperparameters"]))
                        require(policy in grid and policy not in valid and
                                (r["dataset"], r["epoch"], r["split"], r["variant"], r["noise_type"],
                                 r["noise_severity"], r["sample_count"]) == (ds,e,"test",key,noise,level,10000),
                                f"Bad policy or sample metadata: {path}")
                        valid.add(policy)
                        if (key,policy) in summary:
                            require(np.allclose(summary[key,policy], [r["accuracy"],r["compute_savings"]],
                                                rtol=1e-12, atol=1e-12), f"Summary disagrees with {path}")
                        seen[policy].add(key)
                    array_path = folder / record["arrays"]
                    if e == epoch:
                        require(file_digest(array_path) == record["arrays_sha256"], f"Prediction checksum mismatch: {path}")
                    with np.load(array_path, allow_pickle=False) as npz:
                        require(np.array_equal(npz["sample_indices"], np.arange(10000)), f"Image order changed: {path}")
                        labs, final = npz["labels"], npz["final_predictions"]
                        require(labs.shape == final.shape == (10000,), f"Wrong prediction count in {path}")
                        identity = record["input_identity"]
                        require(identities.setdefault(key, identity) == identity, f"Input checksum mismatch: {path}")
                        if target_labels is None:
                            target_labels = labs.copy()
                        require(np.array_equal(labs, target_labels), f"Test labels changed: {path}")
                        comparison = (labs.tobytes(), final.tobytes())
                        require(peers.setdefault(key, comparison) == comparison, f"Labels or final predictions differ: {path}")
                        if dense and e == epoch:
                            metadata = dict(dataset=ds, model_architecture=arch, checkpoint=str(snap),
                                            checkpoint_sha256=snap_hash, backbone_sha256=backbone_hash, epoch=e,
                                            split="test", noise_type=noise, severity=level, source_file=str(path),
                                            source_npz=str(array_path), input_sha256=identity)
                            all_points.extend(extract_points(record, npz, manifest, metadata))
                    if dense and "two_site_control" in record["details"]:
                        ctrl=record["details"]["two_site_control"]
                        require(ctrl["classification_positions"] == [*STAGE_EXIT_IDS,"final"] and ctrl["patience"] == 2
                                and sum(ctrl["exit_counts"]) == ctrl["metrics"]["sample_count"] == 10000, f"Bad control: {path}")
                        seen["control"].add(key)
                for policy in [*sorted(grid), *(["control"] if dense else [])]:
                    method, params = ("patience", (("patience",2),)) if policy == "control" else policy
                    missing = [k for k in KEYS if k not in seen[policy]]
                    inventory.append(dict(dataset=ds, model_architecture=CONTROL if policy=="control" else arch,
                                          checkpoint=str(snap), checkpoint_sha256=snap_hash, epoch=e, strategy=method,
                                          **dict(params), four_noise_conditions=len(KEYS)-len(missing),
                                          missing_conditions=" ".join(missing), clean_validation_saved="validation" in files,
                                          saved_corruption_conditions=sum(f"{n}_{s}" in files for n in CIFAR_C_CORRUPTIONS for s in range(1,6)),
                                          summary_csv_present=bool(folder and (folder/"summary.csv").is_file()),
                                          metrics_directory=source,
                                          specification_sha256=digest(manifest["specification"]) if manifest else None))
    return pd.DataFrame(all_points), pd.DataFrame(inventory)


def official_identities(ds):
    """Optional independent comparison to local CIFAR pixels and official labels. No download."""
    from torchvision.datasets import CIFAR10, CIFAR100
    from evaluations.evaluation_data import load_cifar_c
    from utils.cifar_paths import cifar_root
    root = cifar_root(Path("data"), ds)
    clean = (CIFAR10 if ds == "cifar10" else CIFAR100)(str(root), train=False, download=False)
    labels = np.asarray(clean.targets, dtype="<i8")
    ids = np.arange(len(labels), dtype="<i8")
    result = {}
    for noise, level in CONDITIONS:
        pixels = load_cifar_c(root, ds, noise, level, clean.targets) if level else clean.data
        h = hashlib.sha256(np.ascontiguousarray(pixels))
        h.update(labels.tobytes())
        h.update(ids.tobytes())
        result[condition_key(noise,level)] = h.hexdigest()
    return result, labels
