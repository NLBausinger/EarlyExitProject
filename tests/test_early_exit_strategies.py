import unittest

import numpy as np

from utils.early_exit_strategies import Policy, apply_policy, select_exits
from utils.exit_references import (
    _normalize_rows, fit_e2cm, fit_nn, nn_agreement, nn_policy_exits, predict_e2cm,
)


class StoppingPolicyTests(unittest.TestCase):
    def test_confidence_uses_first_threshold_match_and_final_fallback(self):
        predictions = np.array([[2, 1, 2], [1, 0, 1], [0, 2, 1]])
        scores = np.array([[0.5, 0.9, 0.6], [0.4, 0.3, 0.2], [0.4, 0.6, 0.5]])
        final = np.array([0, 2, 0])
        selected, classes = apply_policy(Policy("confidence", threshold=0.5), predictions, final, scores)
        np.testing.assert_array_equal(selected, [0, 3, 1])
        np.testing.assert_array_equal(classes, [2, 2, 2])
        np.testing.assert_array_equal(
            select_exits(Policy("confidence", threshold=0.6), predictions, scores), [1, 3, 1]
        )

    def test_two_head_hybrid_confidence_then_agreement(self):
        predictions = np.array([[0, 1], [1, 1], [0, 1], [2, 2]])
        scores = np.array([[0.75, 0.99], [0.4, 0.5], [0.74, 1.0], [0.9, 0.3]])
        policy = Policy("hybrid", threshold=0.75)
        selected, classes = apply_policy(policy, predictions, np.array([2, 0, 2, 1]), scores)
        np.testing.assert_array_equal(selected, [0, 1, 2, 0])
        np.testing.assert_array_equal(classes, [0, 1, 2, 2])
        with self.assertRaisesRegex(ValueError, "exactly two"):
            select_exits(policy, predictions[:, :1], scores[:, :1])

    def test_patience_counts_consecutive_exits_and_resets(self):
        predictions = np.array([[2, 2, 1, 1, 1], [0, 1, 2, 2, 1], [1, 1, 1, 1, 1]])
        final = np.array([0, 0, 0])
        selected, classes = apply_policy(Policy("patience", patience=3), predictions, final)
        np.testing.assert_array_equal(selected, [4, 5, 2])
        np.testing.assert_array_equal(classes, [1, 0, 1])
        np.testing.assert_array_equal(
            select_exits(Policy("patience", patience=2), predictions), [1, 3, 1]
        )

    def test_e2cm_has_strict_per_exit_thresholds(self):
        predictions = np.array([[0, 1, 1], [1, 0, 0]])
        scores = np.array([[0.5, 0.61, 0.8], [0.5, 0.6, 0.7]])
        thresholds = [0.5, 0.6, 0.7]
        policy = Policy("e2cm", threshold=thresholds)
        thresholds[0] = 0.0
        np.testing.assert_array_equal(select_exits(policy, predictions, scores), [1, 3])
        with self.assertRaisesRegex(ValueError, "one threshold per"):
            select_exits(Policy("e2cm", threshold=[0.5]), predictions, scores)

    def test_typed_probability_ranges(self):
        for invalid in (True, False, np.bool_(True), float("nan"), float("inf"), 0, 1.01):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Policy("confidence", threshold=invalid)
        self.assertEqual(Policy("confidence", threshold=1).threshold, 1.0)
        self.assertEqual(Policy("e2cm", threshold=(0, 1)).threshold, (0.0, 1.0))
        self.assertEqual(Policy("nearest_neighbor", threshold=0, k=1).threshold, 0.0)

    def test_nn_uses_strict_threshold(self):
        predictions = [[0, 1], [0, 0]]
        scores = [[0.6, 0.8], [0.6, 0.6]]
        result = select_exits(Policy("nearest_neighbor", threshold=0.6, k=5), predictions, scores)
        np.testing.assert_array_equal(result, [1, 2])


class E2CMTests(unittest.TestCase):
    def test_fit_uses_all_training_rows_for_each_distance_scale(self):
        training = np.array([[0.0], [2.0], [8.0], [12.0]])
        reference = fit_e2cm([training, 2 * training], [0, 0, 1, 1], num_classes=2, batch_size=3)
        np.testing.assert_allclose(reference.centroids[0], [[1], [10]])
        np.testing.assert_allclose(reference.distance_scales[0], [5, 5.5])
        query = np.array([[0.0], [5.45], [10.0]])
        predictions, scores = predict_e2cm(reference, [query, 2 * query])
        distances = np.abs(query - [[1, 10]]) / [[5, 5.5]]
        probabilities = np.exp(-distances)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(predictions, [[0, 0], [1, 1], [1, 1]])
        np.testing.assert_allclose(scores, np.repeat(probabilities.max(axis=1)[:, None], 2, axis=1))

    def test_degenerate_centroids_are_finite(self):
        reference = fit_e2cm([np.ones((3, 2))], [0, 1, 1], num_classes=2)
        predictions, scores = predict_e2cm(reference, [np.ones((1, 2))])
        np.testing.assert_array_equal(predictions, [[0]])
        np.testing.assert_allclose(scores, [[0.5]])

    def test_fit_rejects_missing_classes(self):
        with self.assertRaisesRegex(ValueError, "cover all classes"):
            fit_e2cm([[[0.0], [1.0]]], [0, 2], num_classes=3)


def brute_agreement(training, query, neighbors):
    training_norms = np.linalg.norm(training, axis=-1, keepdims=True)
    query_norms = np.linalg.norm(query, axis=-1, keepdims=True)
    training_normed = training / np.where(training_norms == 0, 1, training_norms)
    query_normed = query / np.where(query_norms == 0, 1, query_norms)
    result = {k: np.empty(query.shape[:2]) for k in neighbors}
    for index in range(training.shape[1]):
        distances = ((query_normed[:, None, index] - training_normed[None, :, index]) ** 2).sum(axis=-1)
        zero_queries = query_norms[:, index, 0] == 0
        distances[zero_queries] = training_norms[:, index, 0] > 0
        nearest = np.argsort(distances, axis=1, kind="stable")
        labels = training[:, index].argmax(axis=-1)[nearest]
        agree = labels == query[:, index].argmax(axis=-1)[:, None]
        for k in neighbors:
            result[k][:, index] = agree[:, :k].mean(axis=1)
    return result


class NearestNeighborTests(unittest.TestCase):
    def test_uniform_training_predictions_need_no_neighbor_distances(self):
        training = np.array([[[4., 1.]], [[3., 2.]], [[6., 0.]], [[2., -1.]]])
        queries = np.array([[[2., 1.]], [[0., 2.]]])
        reference = fit_nn(training)

        def unexpected_search(*_):
            self.fail("Neighbor membership cannot change uniform reference agreement.")

        result = nn_agreement(reference, queries, [1, 3], search=unexpected_search)
        for values in result.values():
            np.testing.assert_array_equal(values, [[1.], [0.]])
        policy = Policy("nearest_neighbor", k=3, threshold=0.99)
        decisions = nn_policy_exits(reference, queries, [policy], search=unexpected_search)
        np.testing.assert_array_equal(decisions[policy], [0, 1])

    def test_blockwise_reference_fit_preserves_exit_major_values(self):
        generator = np.random.default_rng(37)
        logits = generator.normal(size=(513, 3, 10)).astype(np.float32)
        logits[[0, 255, 256, 512], 1, :] = 0
        for values in (logits, logits[:, ::2, :].astype(np.float64)[::-1]):
            with self.subTest(dtype=values.dtype, exits=values.shape[1]):
                fitted = fit_nn(values)
                for index in range(values.shape[1]):
                    rows = values[:, index]
                    np.testing.assert_array_equal(fitted.normalized_logits[index], _normalize_rows(rows))
                    np.testing.assert_array_equal(fitted.predictions[index], rows.argmax(axis=1))
                    np.testing.assert_array_equal(fitted.squared_norms[index], np.any(rows != 0, axis=1))
        logits[256, 1, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "logits must be finite"):
            fit_nn(logits)

    def test_search_matches_brute_force_for_multiple_neighbors_and_exits(self):
        generator = np.random.default_rng(42)
        training = generator.normal(size=(11, 3, 5))
        queries = generator.normal(size=(7, 3, 5))
        training[0, 0] = 0
        queries[0, 0] = 0
        reference = fit_nn(training)
        neighbors = [1, 3, 7]
        expected = brute_agreement(training, queries, neighbors)
        for reference_chunk in (2, 4, 11):
            observed = nn_agreement(
                reference, queries, neighbors, query_chunk_size=3, reference_chunk_size=reference_chunk
            )
            for k in neighbors:
                np.testing.assert_array_equal(observed[k], expected[k])

    def test_equal_distances_use_reference_order_even_at_chunk_boundary(self):
        training = np.array([[0, 1], [1, 0], [1, 0], [-1, -1], [0, 0]], dtype=float)[:, None, :]
        query = np.array([[[1, 1]]], dtype=float)
        reference = fit_nn(training)
        for chunk_size in (1, 2, 5):
            first_only = nn_agreement(reference, query, [1], reference_chunk_size=chunk_size)
            self.assertEqual(first_only[1][0, 0], 0)
            observed = nn_agreement(reference, query, [1, 2, 3], reference_chunk_size=chunk_size)
            self.assertEqual(observed[1][0, 0], 0)
            self.assertEqual(observed[2][0, 0], 0.5)
            self.assertEqual(observed[3][0, 0], 2 / 3)

    def test_near_ties_are_refined_before_tie_breaking(self):
        training = np.array([[1, 0], [1e-9, 1], [1e-9, 1], [-1, 0]], dtype=np.float32)[:, None, :]
        query = np.array([[[1, 1]]], dtype=np.float32)
        reference = fit_nn(training)
        for chunk_size in (1, 2, 4):
            with self.subTest(chunk_size=chunk_size):
                observed = nn_agreement(reference, query, [1, 2, 3], reference_chunk_size=chunk_size)
                self.assertEqual(observed[1][0, 0], 0)
                self.assertEqual(observed[2][0, 0], 0)
                self.assertEqual(observed[3][0, 0], 1 / 3)

    def test_pruning_keeps_exact_sweep_results(self):
        generator = np.random.default_rng(42)
        training = generator.normal(size=(9, 4, 3))
        queries = generator.normal(size=(7, 4, 3))
        reference = fit_nn(training)
        neighbors = [2, 3, 5]
        policies = [
            Policy("nearest_neighbor", threshold=threshold, k=k)
            for k in neighbors
            for threshold in (0.0, 0.4, 0.8, 1.0)
        ]
        full = nn_agreement(reference, queries, neighbors, query_chunk_size=2, reference_chunk_size=3)
        pruned = nn_policy_exits(
            reference, queries, policies, query_chunk_size=2, reference_chunk_size=3
        )
        predictions = queries.argmax(axis=-1)
        for policy in policies:
            np.testing.assert_array_equal(pruned[policy], select_exits(policy, predictions, full[policy.k]))

    def test_oversize_neighbor_count_is_rejected(self):
        training = np.ones((3, 1, 2))
        with self.assertRaisesRegex(ValueError, "fit the nonempty training reference"):
            nn_agreement(fit_nn(training), training, [4])


if __name__ == "__main__":
    unittest.main()

