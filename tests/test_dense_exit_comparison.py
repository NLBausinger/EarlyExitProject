"""Small CPU fixtures for the 82-head study; no CIFAR files required."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from evaluations.compare_82_exit_reports import paired_points
from evaluations.compare_82_exit_strategies import PATIENCE, score_condition
from models.resnet56 import ALL_EXIT_IDS, STAGE_EXIT_IDS, ResNet56
from utils.early_exit_experiment import profiles_for
from utils.early_exit_strategies import Policy
from utils.exit_compute import compute_profile
from utils.experiment_refs import Batch, fit_references


class DenseExitComparisonTests(unittest.TestCase):
    def test_masked_cost_is_the_cost_of_a_native_two_site_model(self):
        model = ResNet56(10)
        masked = compute_profile(model, "patience", active_exit_ids=STAGE_EXIT_IDS)
        native = compute_profile(ResNet56(10, exit_ids=STAGE_EXIT_IDS), "patience")
        dense = compute_profile(model, "patience")
        np.testing.assert_array_equal(masked.costs, native.costs)
        self.assertEqual(masked.total_baseline, dense.total_baseline)
        columns = [ALL_EXIT_IDS.index(name) for name in STAGE_EXIT_IDS]
        self.assertEqual(columns, [27, 54])
        self.assertTrue(np.all(masked.costs < dense.costs[columns + [-1]]))

    def test_routes_group_accuracy_and_control_on_identical_predictions(self):
        model = ResNet56(10)
        rng = np.random.default_rng(42)
        sites = len(ALL_EXIT_IDS)
        labels = np.array([0, 1, 1, 1])
        votes = np.tile(np.arange(sites) % 2, (4, 1))
        votes[[0, 3]] = 0
        votes[1, 2] = votes[1, 54] = 1
        scores = np.full((4, sites), 0.9)
        scores[:, 0] = [0.75, 0.5, 0.5, 0.5]
        features = tuple(rng.normal(size=(4, 3)) for _ in ALL_EXIT_IDS)
        batch = Batch(labels, np.arange(4), labels.copy(), votes, scores,
                      np.eye(2)[votes], features)
        references = fit_references(features, batch.logits, np.array([0, 1, 0, 1]), 2)
        base = [Policy("confidence", threshold=.75), *(Policy("patience", patience=p) for p in PATIENCE),
                Policy("e2cm", threshold=.5), Policy("nearest_neighbor", threshold=.6, k=2)]
        hybrids = [Policy("hybrid", threshold=t) for t in (.75, .99)]
        profiles = profiles_for(model, base + hybrids, 4)
        control = compute_profile(model, "patience", active_exit_ids=STAGE_EXIT_IDS)
        arrays, rows, details = score_condition(
            [batch], base, hybrids, profiles, control, references, None,
            SimpleNamespace(nn_query_chunk=4, nn_reference_chunk=4))
        stops = arrays["selected_exit_indices"]
        np.testing.assert_array_equal(stops[-2], [0, 2, 82, 1])
        for index, p in enumerate(PATIENCE, start=1):
            self.assertEqual(stops[index, 0], p - 1)
            self.assertEqual(stops[index, 2], 82)
        np.testing.assert_array_equal(arrays["two_site_control_exit_indices"], [1, 1, 2, 1])
        self.assertEqual(details["two_site_control"]["exit_counts"], [0, 3, 1])
        for row in details["exit_counts_by_policy"]:
            self.assertEqual((len(row), sum(row)), (83, 4))
        self.assertEqual(rows[-2]["first_confidence_correct"], 1)
        self.assertEqual(rows[-2]["later_agreement_accuracy"], .5)
        self.assertEqual(rows[-2]["full_depth_count"], 1)
        self.assertIsNone(rows[-1]["first_confidence_accuracy"])
        self.assertEqual(rows[1]["wrong_agreement_fixed_by_final_count"], 1)

    def test_comparison_rejects_changed_final_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, final in (("dense", 1), ("mixed", 0)):
                folder = root / name
                folder.mkdir()
                (folder / "clean.json").write_text(json.dumps(dict(
                    dataset="cifar10", variant="clean", input_identity="same", arrays="clean.npz")))
                np.savez(folder / "clean.npz", sample_indices=[0], labels=[0], final_predictions=[final])
            with self.assertRaisesRegex(ValueError, "final_predictions"):
                list(paired_points(root / "dense/clean.json", root / "mixed"))
