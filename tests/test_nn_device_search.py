import unittest
from unittest.mock import patch

import numpy as np

from utils.early_exit_strategies import Policy
from utils.exit_references import _normalize_rows, fit_nn, nn_agreement, nn_policy_exits
from utils.nn_device_search import NNDeviceSearch


def exact_rows(reference, queries, exit_index, k):
    rows = reference.normalized_logits[exit_index].astype(np.float64)
    distances = reference.squared_norms[exit_index] - 2 * (queries.astype(np.float64) @ rows.T)
    return np.argsort(distances, axis=1, kind="stable")[:, :k]


class NNDeviceSearchTests(unittest.TestCase):
    def test_certified_and_ambiguous_search_match_float64(self):
        rng = np.random.default_rng(25)
        training = rng.normal(size=(149, 1, 6)).astype(np.float32)
        training[:15, 0] = training[15, 0]
        training[0, 0] = 0
        query = rng.normal(size=(12, 6)).astype(np.float32)
        query[0] = 0
        query[1] = training[15, 0]
        normalized = _normalize_rows(query)
        reference = fit_nn(training)
        search = NNDeviceSearch(reference, "cpu", spill=5)
        for _ in range(2):
            actual = search(0, normalized, 7, 16)
            np.testing.assert_array_equal(actual, exact_rows(reference, normalized, 0, 7))
        self.assertEqual(search.stats.queries, 24)
        self.assertEqual(search.stats.staged_exits, 1)
        self.assertEqual(search.stats.fallback_queries, 4)
        self.assertEqual(search.stats.ambiguous_queries, 4)
        self.assertEqual(search.stats.accelerated_queries, 20)

    def test_all_candidates_are_refined_and_ties_use_training_order(self):
        training = np.array([[1, 0], [1e-9, 1], [1e-9, 1], [-1, 0]], dtype=np.float32)[:, None, :]
        queries = _normalize_rows(np.array([[1, 1], [0, 0]], dtype=np.float32))
        reference = fit_nn(training)
        search = NNDeviceSearch(reference, "cpu", spill=4)
        np.testing.assert_array_equal(search(0, queries, 2, 2), [[1, 2], [0, 1]])
        self.assertEqual(search.stats.accelerated_queries, 2)
        self.assertEqual(search.stats.fallback_queries, 0)

    def test_policy_injection_produces_same_scores_and_exits(self):
        rng = np.random.default_rng(31)
        reference = fit_nn(rng.normal(size=(49, 3, 5)).astype(np.float32))
        queries = rng.normal(size=(6, 3, 5)).astype(np.float32)
        search = NNDeviceSearch(reference, "cpu", spill=5)
        policies = [
            Policy("nearest_neighbor", k=k, threshold=threshold)
            for k in (1, 4)
            for threshold in (0.4, 0.8, 1.0)
        ]
        expected = nn_agreement(reference, queries, (1, 4))
        observed = nn_agreement(reference, queries, (1, 4), query_chunk_size=3, search=search)
        for k in expected:
            np.testing.assert_array_equal(observed[k], expected[k])
        expected_exits = nn_policy_exits(reference, queries, policies)
        observed_exits = nn_policy_exits(reference, queries, policies, search=search)
        for policy in policies:
            np.testing.assert_array_equal(observed_exits[policy], expected_exits[policy])
        self.assertEqual(search.stats.staged_exits, 3)

    def test_unsupported_operation_falls_back_and_disables_search(self):
        training = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)[:, None, :]
        queries = _normalize_rows(training[:, 0])
        reference = fit_nn(training)
        search = NNDeviceSearch(reference, "cpu")
        with patch("utils.nn_device_search.torch.topk", side_effect=RuntimeError("unsupported")) as topk:
            for _ in range(2):
                actual = search(0, queries, 2, 2)
                np.testing.assert_array_equal(actual, exact_rows(reference, queries, 0, 2))
        self.assertEqual(topk.call_count, 1)
        self.assertEqual(search.stats.fallback_queries, 6)
        self.assertEqual(search.stats.staged_bytes, 0)
        self.assertIn("unsupported", search.stats.disable_reason)

    def test_staging_budget_uses_cpu_fallback(self):
        training = np.array([[1, 0], [0, 1]], dtype=np.float32)[:, None, :]
        queries = _normalize_rows(training[:, 0])
        reference = fit_nn(training)
        search = NNDeviceSearch(reference, "cpu", max_reference_bytes=1)
        np.testing.assert_array_equal(search(0, queries, 1, 2), [[0], [1]])
        self.assertEqual(search.stats.fallback_queries, 2)
        self.assertEqual(search.stats.staged_exits, 0)

    def test_distance_check_falls_back_on_reduced_precision(self):
        training = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)[:, None, :]
        queries = _normalize_rows(training[:, 0])
        reference = fit_nn(training)
        search = NNDeviceSearch(reference, "cpu")
        wrong_scores = np.array([[10, 11], [10, 11], [10, 11]], dtype=np.float32)
        indices = np.array([[1, 2], [0, 2], [0, 1]])
        with patch.object(search, "_candidates", return_value=(wrong_scores, indices)):
            np.testing.assert_array_equal(search(0, queries, 1, 2), [[0], [1], [2]])
        self.assertEqual(search.stats.ambiguous_queries, 3)
        self.assertEqual(search.stats.fallback_queries, 3)
        self.assertIn("rounding error bound", search.stats.disable_reason)

    def test_precision_setting_falls_back_before_staging(self):
        training = np.array([[1, 0], [0, 1]], dtype=np.float32)[:, None, :]
        queries = _normalize_rows(training[:, 0])
        reference = fit_nn(training)
        search = NNDeviceSearch(reference, "cpu")
        with patch("utils.nn_device_search.torch.get_float32_matmul_precision", return_value="high"):
            np.testing.assert_array_equal(search(0, queries, 1, 2), [[0], [1]])
        self.assertIn("highest", search.stats.disable_reason)
        self.assertEqual(search.stats.staged_exits, 0)


if __name__ == "__main__":
    unittest.main()

