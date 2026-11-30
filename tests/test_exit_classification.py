import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utils.exit_classification import (
    NO_PROBABILITIES, calibration_metrics, classification_metrics, export_classification,
)
from utils.experiment_state import RunRecords, SCHEMA_VERSION


def fixture_record(run, variant):
    clean = variant == "official_clean"
    confidence = 'confidence:{"threshold": 0.5}'
    e2cm = 'e2cm:{"threshold": 0.75}'
    base = {
        "dataset": "cifar10",
        "variant": variant,
        "dataset_source": "official_cifar" if clean else "generated_images",
        "noise_type": "clean" if clean else "gaussian",
        "noise_parameter": None if clean else "additive_sigma",
        "noise_parameter_value": None if clean else 0.5,
        "checkpoint": "test.pt",
        "checkpoint_sha256": "test-sha",
        "exit_head_architecture": "linear",
        "exit_head_hidden_multiplier": 1.0,
        "operating_point": "exploratory_sweep",
        "sample_count": 4,
    }
    rows = [
        dict(base, strategy="e2cm", strategy_hyperparameters=e2cm.split(":", 1)[1], accuracy=0.75),
        dict(base, strategy="confidence", strategy_hyperparameters=confidence.split(":", 1)[1],
             accuracy=0.25),
    ]
    arrays = {
        "sample_indices": np.array([0, 1, 2, 3]),
        "labels": np.array([0, 1, 2, 2]),
        "final_predictions": np.array([0, 1, 2, 0]),
        "head_predictions": np.array([[0], [0], [1], [2]]),
        "e2cm_predictions": np.array([[1], [1], [0], [2]]),
        "selected_exit_indices": np.array([[0, 0, 0, 1], [0, 0, 1, 0]]),
        "head_confidence": np.full((4, 1), 0.9),
    }
    run.commit("cifar10", variant, "fixture-input", rows, arrays, {
        "array_policy_order": [confidence, e2cm], "final_exit_index_zero_based": 1,
    })


class ClassificationMetricTests(unittest.TestCase):
    def test_confusion_and_one_vs_rest_counts(self):
        result = classification_metrics([0, 0, 1, 2, 2], [0, 1, 1, 1, 0], 4)
        self.assertEqual(result["confusion_matrix"], [
            [1, 1, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0],
        ])
        self.assertEqual(result["accuracy"], 0.4)
        self.assertEqual(result["macro_f1"], 0.25)
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertEqual(result["per_class"][0], {
            "class_index": 0, "support": 2, "tp": 1, "fp": 1, "tn": 2, "fn": 1,
            "precision": 0.5, "recall": 0.5, "f1": 0.5, "specificity": 2 / 3,
        })
        self.assertEqual(result["per_class"][3], {
            "class_index": 3, "support": 0, "tp": 0, "fp": 0, "tn": 5, "fn": 0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "specificity": 1.0,
        })
        singleton = classification_metrics([0], [0], 1)
        self.assertEqual(singleton["per_class"][0]["specificity"], 0.0)

    def test_invalid_class_indices(self):
        cases = (
            ([], [], 2), ([0], [1, 1], 2), ([0.5], [0], 2), ([0], [2], 2),
            ([0], [-1], 2), ([0], [0], 0), ([0], [0], True),
        )
        for inputs in cases:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                classification_metrics(*inputs)

    def test_top_label_binning_and_multiclass_brier(self):
        labels = [0, 1]
        probabilities = [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]]
        both_in_one_bin = calibration_metrics(labels, probabilities, n_bins=2)
        self.assertAlmostEqual(both_in_one_bin["ece"], 0.25)
        self.assertAlmostEqual(both_in_one_bin["brier_score"], 0.6)
        self.assertAlmostEqual(calibration_metrics(labels, probabilities, n_bins=10)["ece"], 0.45)
        self.assertEqual(calibration_metrics([0], [[1, 0]])["ece"], 0)
        self.assertEqual(calibration_metrics([0], [[1, 0]])["brier_score"], 0)
        self.assertEqual(calibration_metrics([0], [[0, 1]])["ece"], 1)
        self.assertEqual(calibration_metrics([0], [[0, 1]])["brier_score"], 2)

    def test_calibration_requires_complete_valid_distributions(self):
        cases = (
            ([0], [0.9]), ([0], [[1.0]]), ([0, 1], [[0.6, 0.4]]), ([2], [[0.5, 0.5]]),
            ([0], [[0.9, 0.9]]), ([0], [[-0.01, 1.01]]), ([0], [[np.nan, 1.0]]),
            ([0], [[np.inf, 0.0]]), ([0], [["0.5", "0.5"]]),
        )
        for labels, probabilities in cases:
            with self.subTest(labels=labels, probabilities=probabilities), self.assertRaises(ValueError):
                calibration_metrics(labels, probabilities)
        with self.assertRaises(ValueError):
            calibration_metrics([0], [[0.5, 0.5]], n_bins=0)

    def test_exports_selected_predictions_and_explicit_calibration_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = RunRecords(root / "run", {
                "specification": {
                    "schema": SCHEMA_VERSION, "checkpoints_sha256": {"cifar10": "test-sha"},
                },
            })
            fixture_record(run, "official_clean")
            fixture_record(run, "gaussian_0.50")
            before = {path: path.read_bytes() for path in run.path.rglob("*") if path.is_file()}
            results = export_classification([run.path, run.path], root / "analysis")
            self.assertEqual(len(results), 2)
            self.assertEqual({row["variant"] for row in results}, {"official_clean"})
            metrics_by_strategy = {row["strategy"]: row for row in results}
            self.assertEqual(metrics_by_strategy["confidence"]["accuracy"], 0.25)
            self.assertEqual(metrics_by_strategy["e2cm"]["accuracy"], 0.75)
            with (root / "analysis" / "classification_summary.csv").open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["calibration_status"] == NO_PROBABILITIES for row in rows))
            self.assertTrue(all(row["ece"] == row["brier_score"] == "" for row in rows))
            details = json.loads(
                (root / "analysis" / "classification_details.json").read_text(encoding="utf-8")
            )
            self.assertEqual(details["metadata"]["confusion_axes"], ["true_class", "predicted_class"])
            self.assertEqual(len(details["records"]), 2)
            e2cm = next(row for row in details["records"] if row["strategy"] == "e2cm")
            self.assertEqual(e2cm["confusion_matrix"][2][2], 2)
            self.assertIsNone(e2cm["ece"])
            self.assertIsNone(e2cm["brier_score"])
            self.assertEqual(len(export_classification(
                [run.path], root / "all", all_variants=True,
            )), 4)
            self.assertTrue(all(path.read_bytes() == content for path, content in before.items()))


if __name__ == "__main__":
    unittest.main()
