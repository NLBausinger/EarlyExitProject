import unittest

import numpy as np

from models.resnet56 import ResNet56
from utils.early_exit_metrics import oracle_exits, summarize
from utils.exit_classification import calibration_metrics, classification_metrics
from utils.exit_compute import compute_profile


class ExitMetricTests(unittest.TestCase):
    def test_oracle_positions_and_categories(self):
        labels = np.zeros(6, dtype=int)
        predictions = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0],
                                [1, 0, 1], [1, 1, 1], [1, 1, 0]])
        selected = np.array([0, 0, 2, 2, 2, 2])
        oracle = oracle_exits(labels, predictions)
        np.testing.assert_array_equal(oracle, [1, 0, 0, 1, -1, 2])
        result = summarize(labels, predictions, selected, [1, 3, 5], 4, oracle=oracle)
        self.assertEqual(result["underthinking_count"], 1)
        self.assertEqual(result["optimal_exit_count"], 2)
        self.assertEqual(result["soft_overthinking_count"], 1)
        self.assertEqual(result["hard_overthinking_count"], 1)
        self.assertEqual(result["no_correct_oracle_exit_count"], 1)
        self.assertAlmostEqual(result["underthinking_rate_given_oracle"], 0.2)
        self.assertAlmostEqual(result["oracle_accuracy"], 5 / 6)

    def test_compute_counts_and_fallback_overhead(self):
        model = ResNet56(num_classes=10)
        profile = compute_profile(model, "confidence")
        classifier = model.final_head.classifier
        macs = profile.backbone_conv_macs[-1] + classifier.in_features * classifier.out_features
        self.assertEqual(macs, 125485696)
        self.assertEqual(len(profile.costs), 83)
        self.assertTrue(np.all(np.diff(profile.costs) >= 0))
        self.assertGreater(profile.costs[-1], profile.total_baseline)
        neighbor = compute_profile(model, "nearest_neighbor", reference_count=45000, k=50)
        self.assertGreater(neighbor.costs[-1], profile.costs[-1])
        result = summarize(np.array([0]), np.zeros((1, 83), dtype=int),
                           np.array([82]), neighbor.costs, neighbor.total_baseline)
        self.assertLess(result["compute_savings"], 0)


class ClassificationMetricTests(unittest.TestCase):
    def test_confusion_and_one_vs_rest(self):
        result = classification_metrics([0, 0, 1, 2], [0, 1, 1, 1], 3)
        np.testing.assert_array_equal(result["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        np.testing.assert_array_equal([row["fp"] for row in result["per_class"]], [0, 2, 0])
        np.testing.assert_array_equal([row["tn"] for row in result["per_class"]], [2, 1, 3])
        self.assertAlmostEqual(result["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.5) / 3)

    def test_calibration_requires_full_probability_rows(self):
        result = calibration_metrics([0, 1], [[0.5, 0.5], [0.5, 0.5]])
        self.assertAlmostEqual(result["ece"], 0.0)
        self.assertAlmostEqual(result["brier_score"], 0.5)
        with self.assertRaisesRegex(ValueError, "multinomial"):
            calibration_metrics([0], [[0.7, 0.4]])


if __name__ == "__main__":
    unittest.main()

