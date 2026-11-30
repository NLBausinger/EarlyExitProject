"""Report paired official-clean and corruption outcomes from completed runs."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from utils.experiment_state import SCHEMA_VERSION, atomic_write, json_text


PAIR_CONTEXT_FIELDS = (
    "dataset", "checkpoint", "checkpoint_sha256", "exit_head_architecture",
    "exit_head_hidden_multiplier", "exit_heads_trained", "strategy",
    "strategy_hyperparameters", "operating_point", "variant", "noise_type",
    "noise_severity", "noise_parameter", "noise_parameter_value", "sample_count",
    "sample_subset",
)

RESULT_FIELDS = (
    *PAIR_CONTEXT_FIELDS, "dataset_source", "validation_target_met",
    "accuracy", "final_classifier_accuracy", "compute_savings",
)

PAIR_FIELDS = (
    "corrupt_run_dir", "clean_run_dir", *PAIR_CONTEXT_FIELDS, "clean_operating_point",
    "pair_status", "clean_accuracy", "corrupt_accuracy", "corrupt_minus_clean_accuracy",
    "clean_compute_savings", "corrupt_compute_savings", "remained_correct_count",
    "clean_correct_corrupt_wrong_count", "clean_wrong_corrupt_correct_count", "wrong_both_count",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class VariantRecord:
    run_dir: Path
    arrays_path: Path
    rows: dict
    policy_order: tuple
    final_index: int

    @property
    def context(self):
        return next(iter(self.rows.values()))

    @property
    def model_key(self):
        return self.context["dataset"], self.context["checkpoint_sha256"]

    @property
    def official_clean(self):
        return (self.context["variant"] == "official_clean"
                and self.context["dataset_source"] == "official_cifar"
                and self.context["noise_type"] == "clean")


@dataclass(frozen=True)
class VariantPredictions:
    sample_ids: np.ndarray
    labels: np.ndarray
    by_policy: dict


def read_records(run_dirs):
    records, incomplete = [], []
    seen = set()
    for run_dir in run_dirs:
        specification = read_json(run_dir / "manifest.json")["specification"]
        if specification["schema"] != SCHEMA_VERSION:
            raise ValueError(f"Unsupported record schema in {run_dir}.")
        for path in sorted((run_dir / "variants").glob("*.json")):
            record = read_json(path)
            array_name = record["arrays"]
            if Path(array_name).name != array_name or Path(array_name).suffix != ".npz":
                raise ValueError(f"Invalid array artifact name in {path}.")
            arrays_path = path.with_name(array_name)
            try:
                complete = arrays_path.stat().st_size == record["arrays_bytes"]
            except FileNotFoundError:
                complete = False
            if not complete:
                incomplete.append((run_dir, record["dataset"], record["variant"]))
                continue

            dataset, variant = record["dataset"], record["variant"]
            identity = run_dir, dataset, variant
            if identity in seen:
                raise ValueError(f"Duplicate variant record for {dataset}/{variant} in {run_dir}.")
            seen.add(identity)
            checkpoint_hash = specification["checkpoints_sha256"][dataset]
            details = record["details"]
            order = tuple(details["array_policy_order"])
            final_index = details["final_exit_index_zero_based"]
            rows = {}
            for row in record["rows"]:
                if ((row["dataset"], row["variant"], row["checkpoint_sha256"])
                        != (dataset, variant, checkpoint_hash)):
                    raise ValueError(f"Variant row disagrees with its recorded identity in {path}.")
                parameters = json_text(json.loads(row["strategy_hyperparameters"]))
                policy = row["strategy"] + ":" + parameters
                if policy in rows:
                    raise ValueError(f"Duplicate policy row in {path}.")
                rows[policy] = {field: row.get(field) for field in RESULT_FIELDS}
                rows[policy]["strategy_hyperparameters"] = parameters
            if (not rows or len(order) != len(rows) or set(order) != set(rows)
                    or type(final_index) is not int or final_index < 1):
                raise ValueError(f"Invalid policy order or final exit index in {path}.")
            records.append(VariantRecord(run_dir, arrays_path, rows, order, final_index))
    run_order = {path: index for index, path in enumerate(run_dirs)}

    def record_order(record):
        row = record.context
        parameter = row["noise_parameter_value"]
        return (run_order[record.run_dir], row["dataset"], row["noise_type"] != "clean",
                row["noise_type"], row["noise_parameter"] or "",
                -1 if parameter is None else parameter, row["variant"])

    records.sort(key=record_order)
    return records, incomplete


def integer_array(arrays, name, shape, path):
    if name not in arrays:
        raise ValueError(f"Missing {name} in {path}.")
    data = arrays[name]
    if data.shape != shape or data.dtype.kind not in "iu" or np.any(data < 0):
        raise ValueError(f"Invalid {name} in {path}.")
    return data


def read_predictions(record):
    path = record.arrays_path
    count = record.context["sample_count"]
    if type(count) is not int or count < 1:
        raise ValueError(f"Invalid sample count for {path}.")
    with np.load(path, allow_pickle=False) as arrays:
        ids = integer_array(arrays, "sample_indices", (count,), path)
        order = np.argsort(ids)
        ids = ids[order]
        if np.any(ids[1:] == ids[:-1]):
            raise ValueError(f"Duplicate official sample IDs in {path}.")
        labels = integer_array(arrays, "labels", (count,), path)[order]
        final_index = record.final_index
        selected = integer_array(
            arrays, "selected_exit_indices", (len(record.policy_order), count), path
        )
        if np.any(selected > final_index):
            raise ValueError(f"Selected exit is past the final classifier in {path}.")
        final = integer_array(arrays, "final_predictions", (count,), path)[order]
        intermediate = {}
        predictions = {}
        for policy, exits in zip(record.policy_order, selected):
            row = record.rows[policy]
            source = "e2cm_predictions" if row["strategy"] == "e2cm" else "head_predictions"
            if source not in intermediate:
                intermediate[source] = integer_array(arrays, source, (count, final_index), path)
            exits = exits[order]
            choice = intermediate[source][order, np.minimum(exits, final_index - 1)]
            prediction = np.where(exits == final_index, final, choice)
            if row["sample_count"] != count or not math.isclose(
                float((prediction == labels).mean()), row["accuracy"], rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError(f"Reconstructed accuracy disagrees with {policy} in {path}.")
            predictions[policy] = prediction
    return VariantPredictions(ids, labels, predictions)


def find_baseline(record, predictions, policy, candidates):
    if not candidates:
        return None, "missing_official_clean"
    policy_matches = [(clean, values) for clean, values in candidates if policy in clean.rows]
    if not policy_matches:
        return None, "missing_clean_policy"
    aligned = [
        (clean, values) for clean, values in policy_matches
        if np.array_equal(predictions.sample_ids, values.sample_ids)
        and np.array_equal(predictions.labels, values.labels)
    ]
    if not aligned:
        return None, "sample_identity_mismatch"
    for clean, values in aligned:
        if clean.run_dir == record.run_dir:
            return (clean, values), "paired"
    clean, values = aligned[0]
    if any(
        not np.array_equal(values.by_policy[policy], other.by_policy[policy])
        or clean.rows[policy]["compute_savings"] != option.rows[policy]["compute_savings"]
        for option, other in aligned[1:]
    ):
        return None, "ambiguous_official_clean"
    return (clean, values), "paired"


def pair_variant(record, predictions, candidates):
    for policy, row in record.rows.items():
        baseline, status = find_baseline(record, predictions, policy, candidates)
        output = {field: row[field] for field in PAIR_CONTEXT_FIELDS}
        output.update(corrupt_run_dir=str(record.run_dir), pair_status=status,
                      corrupt_accuracy=row["accuracy"], corrupt_compute_savings=row["compute_savings"])
        if baseline is not None:
            clean, clean_values = baseline
            clean_row = clean.rows[policy]
            clean_correct = clean_values.by_policy[policy] == predictions.labels
            corrupt_correct = predictions.by_policy[policy] == predictions.labels
            lost = int(np.count_nonzero(clean_correct & ~corrupt_correct))
            gained = int(np.count_nonzero(~clean_correct & corrupt_correct))
            output.update(
                clean_run_dir=str(clean.run_dir),
                clean_operating_point=clean_row["operating_point"],
                clean_accuracy=clean_row["accuracy"],
                clean_compute_savings=clean_row["compute_savings"],
                corrupt_minus_clean_accuracy=(gained - lost) / len(predictions.labels),
                remained_correct_count=int(np.count_nonzero(clean_correct & corrupt_correct)),
                clean_correct_corrupt_wrong_count=lost,
                clean_wrong_corrupt_correct_count=gained,
                wrong_both_count=int(np.count_nonzero(~clean_correct & ~corrupt_correct)),
            )
        yield output


def table_row(*values):
    cells = [str(value).replace("|", r"\|").replace("\n", " ") for value in values]
    return "| " + " | ".join(cells) + " |"


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def point_label(strategy, parameters):
    values = json.loads(parameters)
    pieces = []
    for key, value in values.items():
        if isinstance(value, list):
            value = f"{len(value)} exit values"
        pieces.append(f"{key}={value}")
    return f"{strategy} ({', '.join(pieces)})" if pieces else strategy


def series_bounds(values):
    values = sorted(set(values) - {None})
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:g}"
    return f"{values[0]:g} to {values[-1]:g} ({len(values)} values)"


def build_report(run_dirs, records, baseline_records, pairs, incomplete):
    lines = [
        "# Early-exit corruption analysis", "",
        "Fixed policies are paired to official-clean predictions for the same checkpoint and "
        "identical official sample IDs and labels. Theoretical compute savings use the runner’s "
        "operation-count convention. All results come from retrospective exit decisions.", "",
        "## Coverage", "",
    ]
    run_names = {path: f"Run {index}" for index, path in enumerate(run_dirs, start=1)}
    lines.extend(f"- {run_names[path]} — {path}" for path in run_dirs)
    lines.extend([
        "",
        "| Run | Dataset | Checkpoint | Official-clean samples | Corruption variants | Paired policy–variant rows | Unpaired rows |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ])
    groups = defaultdict(list)
    for record in records:
        groups[(record.run_dir, record.model_key)].append(record)
    pair_counts = Counter((Path(r["corrupt_run_dir"]), (r["dataset"], r["checkpoint_sha256"]),
                           r["pair_status"] == "paired") for r in pairs)
    for (run_dir, model), group in groups.items():
        context = group[0].context
        clean_sizes = [r.context["sample_count"] for r in group if r.official_clean]
        corrupt = sum(r.context["noise_type"] != "clean" for r in group)
        lines.append(table_row(
            run_names[run_dir], model[0], context["checkpoint"], clean_sizes[0] if clean_sizes else "—",
            corrupt, pair_counts[run_dir, model, True], pair_counts[run_dir, model, False],
        ))
    if any(row["sample_subset"] for row in pairs) or any(
        record.context["sample_subset"] for record in records
    ):
        lines.extend(["", "Subset results apply to the evaluated official indices."])
    if incomplete:
        lines.extend(["", f"Skipped {len(incomplete)} incomplete variant record(s) with missing or size-mismatched arrays."])
    counts = Counter(row["pair_status"] for row in pairs if row["pair_status"] != "paired")
    reasons = {
        "missing_official_clean": "No official-clean record for the checkpoint",
        "missing_clean_policy": "No official-clean result for that policy",
        "sample_identity_mismatch": "Official-clean sample IDs or labels differ",
        "ambiguous_official_clean": "Matching official-clean runs disagree",
    }
    if counts:
        lines.append("")
        lines.extend(f"- {reasons[status]} — {count} row(s)." for status, count in sorted(counts.items()))

    lines.extend(["", "## Validation-selected operating points", ""])
    clean_rows = []
    for record in baseline_records:
        path = record.run_dir / f"{record.context['dataset']}_calibration.json"
        validation = read_json(path)["strategies"] if path.is_file() else {}
        for policy, row in record.rows.items():
            if row["operating_point"] != "validation_selected":
                continue
            selection = validation.get(row["strategy"], {})
            metrics = selection.get("metrics", {}) if selection.get("policy") == policy else {}
            clean_rows.append(table_row(
                run_names[record.run_dir], row["dataset"], row["checkpoint"],
                point_label(row["strategy"], row["strategy_hyperparameters"]),
                "yes" if row["validation_target_met"] is True else
                "no" if row["validation_target_met"] is False else "—",
                percent(metrics.get("accuracy")), percent(metrics.get("compute_savings")),
                row["sample_count"], percent(row["accuracy"]),
                percent(row["final_classifier_accuracy"]), percent(row["compute_savings"]),
            ))
    if clean_rows:
        lines.extend([
            "| Run | Dataset | Checkpoint | Policy | Validation target met | Validation accuracy | Validation compute savings | Official-clean samples | Official-clean accuracy | Final accuracy | Official-clean compute savings |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *clean_rows,
        ])
    else:
        lines.append("The supplied runs contain no validation-selected official-clean operating points.")

    lines.extend([
        "", "## Native corruption grids", "",
        "Each row uses one dataset, checkpoint, noise family, and native parameter. "
        "Accuracy changes are corruption minus clean. Parameter magnitudes describe their "
        "own corruption process.", "",
    ])
    native = defaultdict(list)
    for row in pairs:
        if row["pair_status"] == "paired":
            native[(Path(row["corrupt_run_dir"]), row["dataset"], row["checkpoint"],
                    row["checkpoint_sha256"], row["sample_count"],
                    row["noise_type"], row["noise_parameter"])].append(row)
    if native:
        lines.extend([
            "| Run | Dataset | Checkpoint | Samples per pair | Noise family | Native parameter | Evaluated native values | Policy scope | Pairs | Accuracy change (pp) | Lost / gained at minimum change |",
            "| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: |",
        ])
        for (run_dir, dataset, checkpoint, _, samples, family, parameter), rows in native.items():
            selected = [row for row in rows if row["operating_point"] == "validation_selected"
                        or row["clean_operating_point"] == "validation_selected"]
            included = selected or rows
            low = min(included, key=lambda row: row["corrupt_minus_clean_accuracy"])
            high = max(row["corrupt_minus_clean_accuracy"] for row in included)
            lines.append(table_row(
                run_names[run_dir], dataset, checkpoint, samples, family, parameter or "—",
                series_bounds(row["noise_parameter_value"] for row in included),
                "validation-selected" if selected else "exploratory sweep", len(included),
                f"{low['corrupt_minus_clean_accuracy'] * 100:+.2f} to {high * 100:+.2f}",
                f"{low['clean_correct_corrupt_wrong_count']} / {low['clean_wrong_corrupt_correct_count']} ({low['variant']})",
            ))
        if any(row["operating_point"] == "validation_selected"
               or row.get("clean_operating_point") == "validation_selected" for row in pairs):
            lines.extend(["", "The CSV retains every available policy, including all exploratory settings."])
    else:
        lines.append("There are no aligned official-clean to corruption pairs in the supplied runs.")
    return "\n".join(lines) + "\n"


def analyze(run_dirs, output_dir):
    run_dirs = tuple(dict.fromkeys(Path(path).resolve() for path in run_dirs))
    records, incomplete = read_records(run_dirs)
    clean_records = [record for record in records if record.official_clean]
    baselines = defaultdict(list)
    for record in clean_records:
        baselines[record.model_key].append((record, read_predictions(record)))
    pairs = []
    for record in records:
        if record.context["noise_type"] != "clean":
            pairs.extend(pair_variant(record, read_predictions(record), baselines[record.model_key]))

    def write_pairs(stream):
        writer = csv.DictWriter(stream, PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(pairs)

    output_dir = Path(output_dir)
    report = build_report(run_dirs, records, clean_records, pairs, incomplete)
    atomic_write(output_dir / "paired_outcomes.csv", write_pairs)
    atomic_write(output_dir / "report.md", lambda stream: stream.write(report))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pairs = analyze(args.run_dir, args.output_dir)
    count = sum(row["pair_status"] == "paired" for row in pairs)
    print(f"Paired {count:,} of {len(pairs):,} corruption policy rows.")
    print(f"Report: {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
