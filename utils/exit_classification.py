"""Optional one-vs-rest classification and probability calibration metrics."""
import argparse
import csv
from pathlib import Path

import numpy as np

from utils.analyze_early_exit import read_predictions, read_records
from utils.experiment_state import atomic_write, write_json


NO_PROBABILITIES = "full_probability_vectors_not_saved"


def class_ids(values, count):
    values = np.asarray(values)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values >= count)):
        raise ValueError(f"Expected a nonempty vector of class IDs in [0, {count}).")
    return values.astype(np.int64, copy=False)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator != 0,
                     out=np.zeros_like(denominator, dtype=float))


def classification_metrics(labels, predicted, class_count):
    """Return row=true confusion and one-vs-rest metrics.

    Undefined per-class ratios are zero. Macro F1 uses every declared class.
    Balanced accuracy averages recall over classes present in the labels.
    """
    if type(class_count) is not int or class_count < 1:
        raise ValueError("class_count must be a positive integer.")
    actual, predicted = class_ids(labels, class_count), class_ids(predicted, class_count)
    if actual.shape != predicted.shape:
        raise ValueError("Labels and predictions must have equal lengths.")
    confusion = np.bincount(actual * class_count + predicted, minlength=class_count**2)
    confusion = confusion.reshape(class_count, class_count)
    support = confusion.sum(axis=1)
    tp = confusion.diagonal()
    fn = support - tp
    fp = confusion.sum(axis=0) - tp
    tn = len(actual) - tp - fn - fp
    recall = divide(tp, support)
    precision = divide(tp, tp + fp)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    specificity = divide(tn, tn + fp)
    covered = support != 0
    per_class = [
        {"class_index": i, "support": int(support[i]), "tp": int(tp[i]), "fp": int(fp[i]),
         "tn": int(tn[i]), "fn": int(fn[i]), "recall": float(recall[i]),
         "precision": float(precision[i]), "f1": float(f1[i]),
         "specificity": float(specificity[i])}
        for i in range(class_count)
    ]
    return {
        "confusion_matrix": confusion.tolist(),
        "accuracy": float(np.mean(actual == predicted)),
        "per_class": per_class,
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[covered].mean()),
    }


def calibration_metrics(labels, probabilities, *, n_bins=15):
    """Top-label ECE with equal-width bins and unnormalized multiclass Brier."""
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    p = np.asarray(probabilities)
    if p.dtype.kind not in "fiu":
        raise ValueError("Probabilities must be numeric multinomial rows.")
    p = p.astype(float, copy=False)
    if (p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Probabilities must be finite multinomial rows summing to one.")
    labels = class_ids(labels, p.shape[1])
    if len(labels) != len(p):
        raise ValueError("Labels and probabilities must have equal lengths.")
    prediction = p.argmax(axis=1)
    confidence = p[np.arange(len(p)), prediction]
    membership = np.minimum((confidence * n_bins).astype(np.int64), n_bins - 1)
    certainty = np.bincount(membership, weights=confidence, minlength=n_bins)
    correct = np.bincount(membership, weights=prediction == labels, minlength=n_bins)
    error = p.copy()
    error[np.arange(len(p)), labels] -= 1
    return {"ece": float(np.abs(correct - certainty).sum() / len(p)),
            "brier_score": float(np.square(error).sum(axis=1).mean())}


def export_classification(run_dirs, output_dir, *, all_variants=False):
    runs = tuple(dict.fromkeys(Path(run).resolve() for run in run_dirs))
    records, _ = read_records(runs)
    rows, details = [], []
    for record in records:
        if not all_variants and not record.official_clean:
            continue
        predictions = read_predictions(record)
        class_count = {"cifar10": 10, "cifar100": 100}[record.context["dataset"]]
        for key, classes in predictions.by_policy.items():
            row = record.rows[key]
            stats = classification_metrics(predictions.labels, classes, class_count)
            item = {
                "run_directory": str(record.run_dir),
                **{field: row[field] for field in (
                    "dataset", "variant", "checkpoint", "exit_head_architecture", "strategy",
                    "strategy_hyperparameters", "operating_point", "sample_count",
                )},
                "accuracy": row["accuracy"],
                "macro_f1": stats["macro_f1"],
                "balanced_accuracy": stats["balanced_accuracy"],
                "ece": None,
                "brier_score": None,
                "calibration_status": NO_PROBABILITIES,
            }
            rows.append(item)
            details.append({**item, "confusion_matrix": stats["confusion_matrix"],
                            "per_class": stats["per_class"]})
    if not rows:
        raise ValueError("The supplied runs have no completed records for the requested variants.")
    output_dir = Path(output_dir)

    def write_csv(stream):
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(output_dir / "classification_summary.csv", write_csv)
    write_json(output_dir / "classification_details.json", {
        "metadata": {"confusion_axes": ["true_class", "predicted_class"],
                     "macro_f1": "All declared classes with undefined ratios set to zero",
                     "balanced_accuracy": "Mean recall over classes present in reference labels"},
        "records": details,
    })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--all-variants", action="store_true")
    args = parser.parse_args()
    count = len(export_classification(args.run_dir, args.output_dir, all_variants=args.all_variants))
    print(f"Saved {count} classification records in {args.output_dir}")


if __name__ == "__main__":
    main()

