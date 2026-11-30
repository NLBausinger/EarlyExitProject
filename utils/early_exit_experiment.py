"""Run trained-head early-exit experiments with one forward pass per batch."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import runpy
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from utils.early_exit_metrics import oracle_exits, summarize
from utils.early_exit_strategies import Policy, select_exits
from utils.eval_model import choose_device, load_model
from utils.exit_compute import compute_profile
from utils.exit_references import nn_policy_exits, predict_e2cm
from utils.experiment_data import (
    SplitDataset, VariantDataset, cifar_class, cifar_transform, file_sha256, variants_for,
)
from utils.experiment_eval_cache import evaluation_batches
from utils.experiment_refs import (
    collect_batch, fit_references, frozen_backbone_identity, reference_inputs, training_data,
)
from utils.experiment_state import SCHEMA_VERSION, RunRecords, digest, directory_lock, json_text, write_json


DATASETS = ("cifar10", "cifar100")
STRATEGIES = ("confidence", "patience", "e2cm", "nearest_neighbor")
METHOD_SOURCES = {
    "e2cm": "Gormez et al., arXiv:2103.01148, Algorithm 1; pooled features at 82 project sites",
    "nearest_neighbor": "Mehra et al., arXiv:2212.01562, Appendix A; exact L2 on normalized head logits",
}
IMPLEMENTATION_FILES = (
    "models/resnet56.py",
    "utils/early_exit_experiment.py",
    "utils/early_exit_metrics.py",
    "utils/early_exit_strategies.py",
    "utils/eval_model.py",
    "utils/eval_strategies.py",
    "utils/exit_compute.py",
    "utils/exit_references.py",
    "utils/experiment_data.py",
    "utils/experiment_eval_cache.py",
    "utils/experiment_refs.py",
    "utils/experiment_state.py",
    "utils/nn_device_search.py",
)
REFERENCE_IMPLEMENTATION_FILES = (
    "models/resnet56.py", "utils/experiment_refs.py", "utils/experiment_data.py",
)


def policy_values(config, name, dataset):
    values = config[name]
    if isinstance(values, dict):
        values = values[dataset]
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError(f"{name} must provide a nonempty list for {dataset}.")
    return values


def make_policies(config, dataset, strategies, exits):
    policies = []
    for strategy in strategies:
        if strategy == "confidence":
            points = policy_values(config, "RESNET_EVAL_CONFIDENCE_THRESHOLDS", dataset)
            policies.extend(Policy(strategy, threshold=t) for t in points)
        elif strategy == "patience":
            points = policy_values(config, "RESNET_EVAL_PATIENCE_VALUES", dataset)
            if any(isinstance(p, bool) or not isinstance(p, int) or not 2 <= p <= exits
                   for p in points):
                raise ValueError(f"Patience must be an integer between 2 and {exits}.")
            policies.extend(Policy(strategy, patience=p) for p in points)
        elif strategy == "e2cm":
            points = policy_values(config, "RESNET_EVAL_E2CM_THRESHOLDS", dataset)
            for point in points:
                if isinstance(point, (list, tuple)):
                    if len(point) != exits:
                        raise ValueError(f"E2CM needs {exits} thresholds for an exit-wise setting.")
                    point = tuple(point)
                policies.append(Policy(strategy, threshold=point))
        elif strategy == "nearest_neighbor":
            neighbors = policy_values(config, "RESNET_EVAL_NN_NEIGHBORS", dataset)
            points = policy_values(config, "RESNET_EVAL_NN_AGREEMENT_THRESHOLDS", dataset)
            for k in neighbors:
                if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                    raise ValueError("Nearest-neighbor counts must be positive integers.")
                policies.extend(Policy(strategy, k=k, threshold=t) for t in points)
        else:
            raise ValueError(f"Unsupported strategy {strategy!r}.")
    return tuple(dict.fromkeys(policies))


def parameters(policy):
    return {key: value for key, value in asdict(policy).items()
            if key != "strategy" and value is not None}


def policy_key(policy):
    return policy.strategy + ":" + json_text(parameters(policy))


def source_versions():
    return {p: file_sha256(Path(__file__).resolve().parent.parent / p)
            for p in IMPLEMENTATION_FILES}


def software_versions(device):
    names = ["torch", "torchvision", "numpy", "pillow", "threadpoolctl"]
    if str(device).startswith("privateuseone"):
        names.append("torch-directml")
    return {"python": platform.python_version(), "platform": platform.platform(),
            **{name: importlib.metadata.version(name) for name in names}}


def validate_configuration(config, args):
    if config.get("RESNET_EVAL_FINAL_FALLBACK", True) is not True:
        raise ValueError("The final classifier fallback is required.")
    strategies = args.strategies or config["RESNET_EVAL_STRATEGIES"]
    if list(strategies) == ["all"]:
        strategies = STRATEGIES
    elif not strategies or set(strategies) - set(STRATEGIES):
        raise ValueError(f"Use 'all' or a selection of {STRATEGIES}.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")
    if not 0 <= args.validation_accuracy_ratio <= 1:
        raise ValueError("--validation-accuracy-ratio must be in [0, 1].")
    batch_size = args.batch_size if args.batch_size is not None else config["RESNET_EVAL_BATCH_SIZE"]
    workers = args.workers if args.workers is not None else config["RESNET_EVAL_WORKERS"]
    if type(batch_size) is not int or batch_size < 1 or type(workers) is not int or workers < 0:
        raise ValueError("Batch size must be positive and workers must be nonnegative integers.")
    if min(args.nn_query_chunk, args.nn_reference_chunk, args.cpu_threads, args.blas_threads) < 1 or args.image_readers < 0:
        raise ValueError("CPU thread and NN chunk sizes must be positive. Image readers can be zero.")
    return tuple(dict.fromkeys(strategies)), batch_size, workers


def collect_variant(batches, policies, e2cm, nearest, args, *, nn_search=None):
    gathered = defaultdict(list)
    taken = {policy: [] for policy in policies}
    nn_policies = [p for p in policies if p.strategy == "nearest_neighbor"]
    for batch in batches:
        if e2cm is not None:
            centroid_preds, centroid_scores = predict_e2cm(e2cm, batch.features)
            gathered["e2cm_predictions"].append(centroid_preds.astype(np.uint8))
            gathered["e2cm_scores"].append(centroid_scores.astype(np.float32))
        if nearest is not None:
            nn_exits = nn_policy_exits(
                nearest, batch.logits, nn_policies,
                query_chunk_size=args.nn_query_chunk, reference_chunk_size=args.nn_reference_chunk,
                search=nn_search,
            )
        gathered["sample_indices"].append(batch.ids.astype(np.int32))
        gathered["labels"].append(batch.labels.astype(np.uint8))
        gathered["final_predictions"].append(batch.final.astype(np.uint8))
        gathered["head_predictions"].append(batch.choices.astype(np.uint8))
        gathered["head_confidence"].append(batch.confidence)
        for policy in policies:
            if policy.strategy == "e2cm":
                selected = select_exits(policy, centroid_preds, centroid_scores)
            elif policy.strategy == "nearest_neighbor":
                selected = nn_exits[policy]
            else:
                selected = select_exits(policy, batch.choices, batch.confidence)
            taken[policy].append(selected.astype(np.uint8))
    arrays = {name: np.concatenate(parts) for name, parts in gathered.items()}
    arrays["selected_exit_indices"] = np.stack([np.concatenate(taken[p]) for p in policies])
    return arrays


def aggregated(arrays, policies, profiles):
    labels = arrays["labels"]
    final = arrays["final_predictions"]
    matrices = {"head_predictions": np.column_stack([arrays["head_predictions"], final])}
    if "e2cm_predictions" in arrays:
        matrices["e2cm_predictions"] = np.column_stack([arrays["e2cm_predictions"], final])
    oracles = {name: oracle_exits(labels, matrix) for name, matrix in matrices.items()}
    rows = []
    for policy, selected in zip(policies, arrays["selected_exit_indices"]):
        source = "e2cm_predictions" if policy.strategy == "e2cm" else "head_predictions"
        profile = profiles[(policy.strategy, policy.k)]
        rows.append(summarize(labels, matrices[source], selected, profile.costs,
                              profile.total_baseline, oracle=oracles[source]))
    return rows


def calibration(path, model, device, policies, profiles, e2cm, nearest, train_data,
                validation_indices, batch_size, workers, args, nn_search):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print("  Selecting operating points on held-out clean validation data", flush=True)
    loader = DataLoader(SplitDataset(train_data, validation_indices),
                        batch_size=batch_size, num_workers=workers, shuffle=False)
    batches = (collect_batch(model, device, data, want_features=e2cm is not None,
                             want_logits=nearest is not None) for data in loader)
    arrays = collect_variant(batches, policies, e2cm, nearest, args, nn_search=nn_search)
    if not np.array_equal(arrays["sample_indices"], validation_indices):
        raise ValueError("Calibration loader changed the stored validation-index order.")
    rows = aggregated(arrays, policies, profiles)
    minimum = args.validation_accuracy_ratio * rows[0]["final_classifier_accuracy"]
    by_strategy = defaultdict(list)
    for policy, metrics in zip(policies, rows):
        by_strategy[policy.strategy].append((policy, metrics))
    winners = {}
    for strategy, candidates in by_strategy.items():
        meets = [pair for pair in candidates if pair[1]["accuracy"] >= minimum]
        best, metrics = max(meets or candidates, key=lambda pair: (
            pair[1]["compute_savings"], pair[1]["accuracy"],
        ) if meets else (pair[1]["accuracy"], pair[1]["compute_savings"]))
        winners[strategy] = {"policy": policy_key(best), "minimum_accuracy": minimum,
                             "target_met": bool(meets), "metrics": metrics}
    fitted = {"split": "held-out official training split", "sample_count": len(validation_indices),
              "minimum_final_accuracy_ratio": args.validation_accuracy_ratio, "strategies": winners}
    write_json(path, fitted)
    return fitted


def profiles_for(model, policies, reference_count):
    result = {}
    for policy in policies:
        key = policy.strategy, policy.k
        if key not in result:
            result[key] = compute_profile(
                model, policy.strategy, reference_count=reference_count, k=policy.k,
            )
    return result


def run_dataset(root, name, path, path_hash, records, config, device, strategies,
                batch_size, workers, version, args):
    model, checkpoint, actual, classes = load_model(path, device)
    trained = checkpoint.get("exit_heads_trained") is True
    architecture = model.exit_head_architecture
    if actual != name:
        raise ValueError(f"Checkpoint {path} reports {actual}, expected {name}.")
    if not trained and not args.allow_untrained_heads:
        raise ValueError(f"Checkpoint has untrained exits: {path}")
    if args.architecture is not None and args.architecture != architecture:
        raise ValueError(f"Checkpoint {path} uses {architecture}, expected {args.architecture}.")
    policies = make_policies(config, name, strategies, len(model.exit_ids))
    data_root = root / args.data_root
    official = cifar_class(name)(root=str(data_root), train=False, download=False)
    if list(official.classes) != checkpoint["class_names"]:
        raise ValueError(f"Checkpoint class order disagrees with the official {name} test order.")
    selected_names = (getattr(args, f"{name}_variants") or args.variants
                      or config["RESNET_EVAL_NOISE_DATASETS"])
    variants = variants_for(data_root, name, selected_names)
    want_features = "e2cm" in strategies
    want_logits = "nearest_neighbor" in strategies
    needs_train = want_features or want_logits or args.calibrate
    cache = root / args.output_dir / "references"
    eval_cache = root / args.output_dir / "evaluation_features" if args.cache_eval_features else None
    cache_identity = None
    if eval_cache is not None:
        cache_identity = {
            "dataset": name, "frozen_weights": frozen_backbone_identity(checkpoint),
            "normalization": [checkpoint["normalization_mean"], checkpoint["normalization_std"]],
            "exit_ids": list(model.exit_ids),
            "pooling": checkpoint["config"]["RESNET_TRAINING_POOLING_MODE"],
            "device": str(device), "software": software_versions(device), "implementation": version,
        }
    reference_count = len(checkpoint["train_indices"]) if want_logits else None
    profiles = profiles_for(model, policies, reference_count)
    compute_key = {
        f"{strategy}:{k}": {
            "exit_ids": list(profile.exit_ids),
            "costs": np.asarray(profile.costs).tolist(),
            "backbone_costs": np.asarray(profile.backbone_costs).tolist(),
            "policy_overhead": np.asarray(profile.overheads).tolist(),
            "predictor_costs": profile.predictor_costs.tolist(),
            "decision_costs": profile.decision_costs.tolist(),
            "cumulative_convolution_macs": profile.backbone_conv_macs.tolist(),
            "final_classifier_cost": profile.final_classifier_cost,
            "full_cost": float(profile.total_baseline),
            "convention": profile.convention,
        }
        for (strategy, k), profile in profiles.items()
    }
    write_json(records.path / f"{name}_compute_profile.json", compute_key)
    model_record = {
        "dataset": name,
        "checkpoint": str(path),
        "checkpoint_sha256": path_hash,
        "exit_head_architecture": architecture,
        "exit_head_hidden_multiplier": model.exit_head_hidden_multiplier,
        "exit_heads_trained": trained,
        "checkpoint_selected_epoch": checkpoint.get("selected_epoch"),
        "seed": checkpoint.get("seed"),
        "exit_head_training_seed": (checkpoint.get("exit_heads_training") or {}).get("seed"),
        "split_seed": checkpoint["config"].get("RESNET_SPLIT_SEED"),
        "train_indices_sha256": digest(checkpoint["train_indices"]),
        "validation_indices_sha256": digest(checkpoint["validation_indices"]),
        "normalization_mean": checkpoint["normalization_mean"],
        "normalization_std": checkpoint["normalization_std"],
        "input_preprocessing": "RGB, ToTensor, checkpoint channel normalization",
        "exit_ids": list(model.exit_ids) + ["final"],
    }
    write_json(records.path / f"{name}_model.json", model_record)
    transform = cifar_transform(checkpoint)
    readers = (ThreadPoolExecutor(args.image_readers) if args.image_readers > 1 and workers == 0
               else nullcontext(None))
    print(f"{name}: {path.name}, {architecture}, {len(variants)} selected variants", flush=True)
    references_ready = False
    e2cm = nearest = fitted = nn_search = None
    with readers as pool:
        for variant in variants:
            images = VariantDataset(variant, official, transform, limit=args.limit, executor=pool)
            if records.completed(name, variant.name, images.identity):
                print(f"  Reusing {name}/{variant.name}", flush=True)
                continue
            if not references_ready and needs_train:
                train_data, train_indices, validation = training_data(name, data_root, checkpoint)
                cached_features, cached_logits, labels = reference_inputs(
                    cache, model, device, checkpoint, path_hash, train_data, train_indices,
                    want_features=want_features, want_logits=want_logits, batch_size=batch_size,
                    workers=workers, implementation=version,
                )
                e2cm, nearest = fit_references(cached_features, cached_logits, labels, classes)
                del cached_features, cached_logits
                if nearest is not None and args.nn_backend != "cpu":
                    from utils.nn_device_search import NNDeviceSearch
                    search_device = device if args.nn_backend == "device" else "cpu"
                    nn_search = NNDeviceSearch(nearest, search_device)
                if args.calibrate:
                    fitted = calibration(records.path / f"{name}_calibration.json", model, device,
                                         policies, profiles, e2cm, nearest, train_data, validation,
                                         batch_size, workers, args, nn_search)
                del train_data
                references_ready = True
            print(f"  Evaluating {name}/{variant.name} ({len(images)} images)", flush=True)
            started = perf_counter()
            loader = DataLoader(images, batch_size=batch_size, shuffle=False, num_workers=workers)
            batches = evaluation_batches(
                model, device, loader, images, want_features=want_features, want_logits=want_logits,
                prefetch=pool is not None and variant.source is not None,
                cache_root=eval_cache, identity=cache_identity,
            )
            arrays = collect_variant(batches, policies, e2cm, nearest, args, nn_search=nn_search)
            if not (np.array_equal(arrays["sample_indices"], np.arange(len(images)))
                    and np.array_equal(arrays["labels"], images.labels)):
                raise ValueError(f"Sample order or labels changed for {name}/{variant.name}.")
            rows = []
            winners = {} if fitted is None else fitted["strategies"]
            for policy, metrics in zip(policies, aggregated(arrays, policies, profiles)):
                winner = winners.get(policy.strategy)
                selected = winner is not None and winner["policy"] == policy_key(policy)
                rows.append({
                    "dataset": name,
                    **variant.metadata(),
                    "checkpoint": path.name,
                    "checkpoint_sha256": path_hash,
                    "exit_head_architecture": architecture,
                    "exit_head_hidden_multiplier": model.exit_head_hidden_multiplier,
                    "exit_heads_trained": trained,
                    "strategy": policy.strategy,
                    "strategy_hyperparameters": json_text(parameters(policy)),
                    "operating_point": "validation_selected" if selected else "exploratory_sweep",
                    "validation_target_met": winner["target_met"] if selected else None,
                    "oracle_prediction_source": "e2cm" if policy.strategy == "e2cm" else "trained_heads",
                    **metrics,
                })
            if args.limit is not None:
                for row in rows:
                    row["sample_subset"] = f"first_{len(images)}_official_indices"
            elapsed = perf_counter() - started
            records.commit(name, variant.name, images.identity, rows, arrays, {
                "evaluation_wall_seconds": elapsed,
                "nn_device_search_totals": asdict(nn_search.stats) if nn_search is not None else None,
                "array_policy_order": [policy_key(p) for p in policies],
                "final_exit_index_zero_based": len(model.exit_ids),
                "classification_positions": list(model.exit_ids) + ["final"],
                "per_exit_accuracy": np.append(
                    (arrays["head_predictions"] == arrays["labels"][:, None]).mean(axis=0),
                    (arrays["final_predictions"] == arrays["labels"]).mean(),
                ).tolist(),
            })
            records.export_summary()
            print(f"  Saved {name}/{variant.name} ({elapsed:.1f}s evaluation)", flush=True)


def run(args, defaults, choose_checkpoint):
    root = args.project_root.resolve()
    config_path = root / args.config
    config = dict(defaults)
    config.update({key: value for key, value in runpy.run_path(str(config_path)).items()
                   if key.startswith("RESNET_EVAL_")})
    if not args.run_name or Path(args.run_name).name != args.run_name:
        raise ValueError("--run-name must be a single directory name.")
    strategies, batch_size, workers = validate_configuration(config, args)
    torch.set_num_threads(args.cpu_threads)
    device, backend = choose_device(args.device)
    selected = tuple(dict.fromkeys(args.datasets))
    paths = {}
    for name in selected:
        forced = getattr(args, f"{name}_checkpoint")
        paths[name] = choose_checkpoint(
            root / args.checkpoint_dir, name, None if forced is None else root / forced,
            args.allow_untrained_heads, architecture=args.architecture or "linear",
        ).resolve()
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    implementation = source_versions()
    reference_version = digest([implementation[name] for name in REFERENCE_IMPLEMENTATION_FILES])
    specification = {
        "schema": SCHEMA_VERSION, "research_methods": METHOD_SOURCES,
        "code_sha256": implementation, "checkpoints_sha256": hashes,
        "config": config, "strategies": strategies, "device": str(device), "backend": backend,
        "software": software_versions(device), "limit": args.limit, "batch_size": batch_size,
        "calibrate": args.calibrate, "validation_accuracy_ratio": args.validation_accuracy_ratio,
        "nn_query_chunk": args.nn_query_chunk, "nn_reference_chunk": args.nn_reference_chunk,
        "nn_backend": args.nn_backend,
        "cpu_threads": args.cpu_threads, "blas_threads": args.blas_threads,
    }
    destination = root / args.output_dir / f"{args.run_name}_{digest(specification)[:16]}"
    metadata = {
        "specification": specification,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": {name: str(path) for name, path in paths.items()},
        "config_path": str(config_path),
        "cache_eval_features": args.cache_eval_features,
        "image_records": {
            "exit_indices": "zero-based; final is the number of intermediate heads",
            "samples": "official CIFAR indices",
            "simulation": "full forward pass with retrospective policy decisions",
            "identity": "official archive MD5 or PNG paths, sizes and modification times, paired with official labels",
        },
    }
    print(f"Run directory: {destination}", flush=True)
    with directory_lock(destination), threadpool_limits(limits=args.blas_threads, user_api="blas"):
        records = RunRecords(destination, metadata)
        for name, path in paths.items():
            run_dataset(root, name, path, hashes[name], records, config, device, strategies,
                        batch_size, workers, reference_version, args)
        records.export_summary()
    return destination

