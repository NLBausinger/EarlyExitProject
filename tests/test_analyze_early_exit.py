import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utils.analyze_early_exit import analyze
from utils.experiment_state import RunRecords, SCHEMA_VERSION, write_json


CONFIDENCE = 'confidence:{"threshold": 0.5}'
E2CM = 'e2cm:{"threshold": 0.9}'
CHECKPOINT_HASH = "fixture-checkpoint"
DATASET = "cifar10"


def new_run(path):
    return RunRecords(path, {
        "specification": {"schema": SCHEMA_VERSION, "checkpoints_sha256": {DATASET: CHECKPOINT_HASH}}
    })


def fixture_variant(run, variant, *, order=(0, 1, 2, 3), labels=(0, 1, 2, 3),
                    ids=(4, 7, 10, 15), strategies=(CONFIDENCE, E2CM), alternate=False):
    clean = variant in ("official_clean", "clean")
    labels = np.asarray(labels, dtype=np.uint8)
    if clean:
        head = [0, 1, 0, 0] if not alternate else [1, 0, 2, 0]
        e2cm, final = [1, 1, 0, 0], [0, 0, 2, 0]
    else:
        head, e2cm, final = [0, 0, 2, 3], [0, 1, 2, 0], [0, 0, 0, 0]
    head, e2cm, final = [np.asarray(values, dtype=np.uint8) for values in (head, e2cm, final)]
    selections = {
        CONFIDENCE: np.asarray([0, 0, 0, 1], dtype=np.uint8),
        E2CM: np.asarray([0, 0, 1, 0], dtype=np.uint8),
    }
    order = list(order)
    arrays = {
        "sample_indices": np.asarray(ids, dtype=np.int32)[order],
        "labels": labels[order],
        "head_predictions": head[order, None],
        "e2cm_predictions": e2cm[order, None],
        "final_predictions": final[order],
        "selected_exit_indices": np.stack([selections[policy][order] for policy in strategies]),
    }
    rows = []
    for policy in reversed(strategies):
        strategy, parameters = policy.split(":", 1)
        matrix = np.column_stack((e2cm if strategy == "e2cm" else head, final))
        correct = matrix[order, selections[policy][order]] == labels[order]
        rows.append({
            "dataset": DATASET,
            "dataset_source": "official_cifar" if variant == "official_clean" else "generated_images",
            "variant": variant, "noise_type": "clean" if clean else "gaussian",
            "noise_parameter": None if clean else "additive_sigma",
            "noise_parameter_value": None if clean else 0.2,
            "noise_severity": 0 if clean else 0.2,
            "checkpoint": "check.pt", "checkpoint_sha256": CHECKPOINT_HASH,
            "exit_head_architecture": "linear", "exit_head_hidden_multiplier": 1.0,
            "exit_heads_trained": True, "strategy": strategy,
            "strategy_hyperparameters": parameters,
            "operating_point": "validation_selected" if strategy == "confidence" else "exploratory_sweep",
            "validation_target_met": True if strategy == "confidence" else None,
            "sample_count": len(order), "sample_subset": "test_subset",
            "accuracy": float(correct.mean()),
            "final_classifier_accuracy": float((final[order] == labels[order]).mean()),
            "compute_savings": 0.1234,
        })
    run.commit(DATASET, variant, "fixture-input", rows, arrays, {
        "array_policy_order": list(strategies), "final_exit_index_zero_based": 1,
    })


class AnalyzeTests(unittest.TestCase):
    def test_counts_policy_sources_final_fallback_and_record_order(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run = new_run(base / "run")
            fixture_variant(run, "official_clean")
            fixture_variant(run, "gaussian_0.20", order=(2, 0, 3, 1))
            write_json(run.path / "cifar10_calibration.json", {
                "strategies": {"confidence": {
                    "policy": CONFIDENCE,
                    "metrics": {"accuracy": 0.7654, "compute_savings": -0.15},
                }},
            })
            before = {path: path.read_bytes() for path in run.path.rglob("*") if path.is_file()}
            output = base / "analysis"
            pairs = analyze([run.path], output)
            self.assertEqual({pair["strategy"] for pair in pairs}, {"confidence", "e2cm"})
            for pair in pairs:
                self.assertEqual(pair["pair_status"], "paired")
                self.assertEqual(pair["remained_correct_count"], 1)
                self.assertEqual(pair["clean_correct_corrupt_wrong_count"], 1)
                self.assertEqual(pair["clean_wrong_corrupt_correct_count"], 1)
                self.assertEqual(pair["wrong_both_count"], 1)
                self.assertEqual(pair["corrupt_minus_clean_accuracy"], 0)
            with (output / "paired_outcomes.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            report = (output / "report.md").read_text(encoding="utf-8")
            self.assertIn("76.54%", report)
            self.assertIn("-15.00%", report)
            self.assertIn("additive_sigma", report)
            self.assertIn("Subset results apply", report)
            self.assertTrue(all(path.read_bytes() == content for path, content in before.items()))

    def test_missing_official_clean_mismatched_ids_and_mismatched_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run = new_run(base / "run")
            fixture_variant(run, "clean")
            fixture_variant(run, "gaussian_0.10", labels=(0, 1, 2, 0))
            fixture_variant(run, "gaussian_0.20", ids=(4, 7, 10, 16))
            fixture_variant(run, "gaussian_0.30", order=(0, 1, 2))
            output = base / "analysis"
            pairs = analyze([run.path], output)
            self.assertEqual(len(pairs), 6)
            self.assertEqual({row["pair_status"] for row in pairs}, {"missing_official_clean"})
            fixture_variant(run, "official_clean")
            pairs = analyze([run.path], output)
            self.assertEqual({row["pair_status"] for row in pairs}, {"sample_identity_mismatch"})
            self.assertTrue(all("remained_correct_count" not in row for row in pairs))

    def test_cross_run_alignment_and_disagreeing_clean_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            corrupt = new_run(base / "corrupt")
            clean = new_run(base / "clean")
            alternate = new_run(base / "alternate")
            fixture_variant(corrupt, "gaussian_0.20")
            fixture_variant(clean, "official_clean", strategies=(CONFIDENCE,))
            fixture_variant(alternate, "official_clean", strategies=(CONFIDENCE,), alternate=True)
            pairs = analyze([corrupt.path, clean.path], base / "analysis")
            first = {row["strategy"]: row for row in pairs}
            self.assertEqual(first["confidence"]["pair_status"], "paired")
            self.assertEqual(first["confidence"]["clean_run_dir"], str(clean.path.resolve()))
            self.assertEqual(first["e2cm"]["pair_status"], "missing_clean_policy")

            pairs = analyze([corrupt.path, clean.path, alternate.path], base / "analysis")
            second = {row["strategy"]: row for row in pairs}
            self.assertEqual(second["confidence"]["pair_status"], "ambiguous_official_clean")


if __name__ == "__main__":
    unittest.main()
