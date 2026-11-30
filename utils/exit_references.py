"""Training references for E2CM and exact nearest-neighbor stopping."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from utils.early_exit_strategies import positive_integer


@dataclass(frozen=True)
class E2CMReference:
    centroids: tuple[np.ndarray, ...]
    distance_scales: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class NNReference:
    """Exit-major normalized training logits, labels from the heads, and norms."""

    normalized_logits: np.ndarray  # [exits, reference rows, classes]
    predictions: np.ndarray  # [exits, reference rows]
    squared_norms: np.ndarray  # [exits, reference rows]

    @cached_property
    def uniform_predictions(self):
        first = self.predictions[:, 0]
        uniform = np.all(self.predictions == first[:, None], axis=1)
        return np.where(uniform, first, -1)


def _matrix(values, sample_count):
    matrix = np.asarray(values)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != sample_count
        or matrix.shape[1] < 1
        or matrix.dtype.kind not in "fiu"
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Each exit needs a finite [samples, features] matrix.")
    return matrix


def _squared_norms(matrix):
    return np.einsum("ij,ij->i", matrix, matrix)


def _squared_l2(queries, references, reference_norms):
    distances = queries @ references.T
    distances *= -2
    distances += _squared_norms(queries)[:, None]
    distances += reference_norms[None, :]
    np.maximum(distances, 0, out=distances)
    return distances


def fit_e2cm(features, labels, num_classes=None, *, batch_size=4096):
    """Fit class means and mean distance to each centroid across the training split."""
    batch_size = positive_integer(batch_size, "Reference batch size")
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or not len(labels):
        raise ValueError("Training labels must be a nonempty one-dimensional integer array.")
    unique = np.unique(labels)
    classes = len(unique) if num_classes is None else positive_integer(num_classes, "Class count")
    if len(unique) != classes or unique[0] != 0 or unique[-1] != classes - 1:
        raise ValueError("Training labels must cover all classes numbered from zero.")
    labels = labels.astype(np.intp, copy=False)
    counts = np.bincount(labels, minlength=classes)
    centroids = []
    distance_scales = []
    for values in features:
        matrix = _matrix(values, len(labels))
        sums = np.zeros((classes, matrix.shape[1]), dtype=np.float64)
        for start in range(0, len(labels), batch_size):
            end = min(start + batch_size, len(labels))
            np.add.at(sums, labels[start:end], matrix[start:end])
        means = sums / counts[:, None]
        mean_norms = _squared_norms(means)
        total_distances = np.zeros(classes, dtype=np.float64)
        for start in range(0, len(labels), batch_size):
            batch = np.asarray(matrix[start:start + batch_size], dtype=np.float64)
            distances = _squared_l2(batch, means, mean_norms)
            np.sqrt(distances, out=distances)
            total_distances += distances.sum(axis=0)
        scale = total_distances / len(labels)
        # A centroid identical to every training vector has no learned scale.
        scale[scale == 0] = 1
        centroids.append(means)
        distance_scales.append(scale)
    if not centroids:
        raise ValueError("E2CM needs training features for at least one exit.")
    return E2CMReference(tuple(centroids), tuple(distance_scales))


def predict_e2cm(reference, features):
    """Return argmax classes and maximum softmax scores from normalized distances."""
    features = tuple(features)
    if len(features) != len(reference.centroids):
        raise ValueError("E2CM features must match the fitted exits.")
    first = np.asarray(features[0])
    if first.ndim != 2:
        raise ValueError("Each exit needs a finite [samples, features] matrix.")
    samples = first.shape[0]
    predictions = np.empty((samples, len(features)), dtype=np.intp)
    scores = np.empty((samples, len(features)), dtype=np.float64)
    rows = np.arange(samples)
    for exit_index, (values, centroids, scales) in enumerate(
        zip(features, reference.centroids, reference.distance_scales)
    ):
        matrix = _matrix(values, samples).astype(np.float64, copy=False)
        if matrix.shape[1] != centroids.shape[1]:
            raise ValueError("E2CM feature width differs from its fitted reference.")
        scaled = _squared_l2(matrix, centroids, _squared_norms(centroids))
        np.sqrt(scaled, out=scaled)
        scaled /= -scales
        prediction = scaled.argmax(axis=1)
        scaled -= scaled[rows, prediction, None]
        np.exp(scaled, out=scaled)
        predictions[:, exit_index] = prediction
        scores[:, exit_index] = 1 / scaled.sum(axis=1)
    return predictions, scores


def _logits(values):
    logits = np.asarray(values)
    if logits.ndim != 3 or not logits.shape[1] or not logits.shape[2] or logits.dtype.kind != "f":
        raise ValueError("Expected floating-point logits shaped [samples, exits, classes].")
    return logits


def _normalize_rows(matrix):
    if not np.isfinite(matrix).all():
        raise ValueError("Nearest-neighbor logits must be finite.")
    norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64))
    norms[norms == 0] = 1
    return (matrix / norms[:, None]).astype(np.float32)


def fit_nn(logits):
    """Store normalized clean-training logits and each exit's own class predictions."""
    logits = _logits(logits)
    samples, exits, classes = logits.shape
    if not samples:
        raise ValueError("Nearest-neighbor fitting needs at least one training sample.")
    normalized = np.empty((exits, samples, classes), dtype=np.float32)
    predictions = np.empty((exits, samples), dtype=np.intp)
    squared_norms = np.empty((exits, samples), dtype=np.float32)
    # Read sample-major caches sequentially, then transpose small blocks into
    # the exit-major layout required by neighbor search.
    for start in range(0, samples, 256):
        end = min(start + 256, samples)
        batch = logits[start:end]
        vectors = _normalize_rows(batch.reshape(-1, classes)).reshape(batch.shape)
        normalized[:, start:end] = vectors.transpose(1, 0, 2)
        predictions[:, start:end] = batch.argmax(axis=2).T
        # Use the mathematical unit norm for nonzero normalized vectors so
        # float32 rounding does not turn an equal distance into an ordering.
        squared_norms[:, start:end] = np.any(batch != 0, axis=2).T
    return NNReference(normalized, predictions, squared_norms)


def _exact_candidates(queries, refs, ref_norms, count):
    """Shortlist with float32 GEMM, then rank candidates in float64."""
    if len(refs) <= count:
        distances = np.empty((len(queries), len(refs)), dtype=np.float64)
        for row, query in enumerate(queries):
            dots = np.einsum("ij,j->i", refs, query, dtype=np.float64)
            distances[row] = ref_norms - 2 * dots
        return np.broadcast_to(np.arange(len(refs)), distances.shape), distances

    # The query term of squared L2 is constant within its row.
    approximate = queries @ refs.T
    approximate *= -2
    approximate += ref_norms[None, :]
    cutoff = np.partition(approximate, count - 1, axis=1)[:, count - 1].copy()
    # Both normalized vector norms are at most 1 plus rounding. Cauchy-Schwarz
    # therefore bounds the sum of absolute dot-product terms near 1. This margin
    # conservatively covers rounding at both the cutoff and each candidate.
    margin = 8 * (refs.shape[1] + 1) * np.finfo(np.float32).eps
    indices = np.empty((len(queries), count), dtype=np.intp)
    distances = np.empty((len(queries), count), dtype=np.float64)
    nonzero_queries = (queries != 0).any(axis=1)
    if not nonzero_queries.all():
        zero_refs = np.flatnonzero(ref_norms == 0)[:count]
        unit_refs = np.flatnonzero(ref_norms != 0)[:count]
        closest_to_zero = np.concatenate((zero_refs, unit_refs))[:count]
        indices[~nonzero_queries] = closest_to_zero
        distances[~nonzero_queries] = ref_norms[closest_to_zero]
    for row in np.flatnonzero(nonzero_queries):
        candidates = np.flatnonzero(approximate[row] <= cutoff[row] + margin)
        dots = np.einsum("ij,j->i", refs[candidates], queries[row], dtype=np.float64)
        exact = ref_norms[candidates] - 2 * dots
        if len(candidates) > count:
            order = np.lexsort((candidates, exact))[:count]
            candidates = candidates[order]
            exact = exact[order]
        indices[row] = candidates
        distances[row] = exact
    return indices, distances


def _nearest_rows(queries, refs, ref_norms, k, reference_chunk_size):
    best_indices = np.empty((len(queries), 0), dtype=np.intp)
    best_distances = np.empty((len(queries), 0), dtype=np.float64)
    for start in range(0, len(refs), reference_chunk_size):
        end = min(start + reference_chunk_size, len(refs))
        local, distances = _exact_candidates(queries, refs[start:end], ref_norms[start:end], k)
        merged_indices = np.concatenate((best_indices, local + start), axis=1)
        merged_distances = np.concatenate((best_distances, distances), axis=1)
        order = np.lexsort((merged_indices, merged_distances), axis=1)[:, :k]
        best_indices = np.take_along_axis(merged_indices, order, axis=1)
        best_distances = np.take_along_axis(merged_distances, order, axis=1)
    return best_indices


def _check_nn_inputs(reference, logits, neighbors, query_chunk_size, reference_chunk_size):
    logits = _logits(logits)
    exits, training_samples, classes = reference.normalized_logits.shape
    if logits.shape[1:] != (exits, classes):
        raise ValueError("Query logits must match fitted nearest-neighbor exits and classes.")
    neighbors = tuple(sorted({positive_integer(value, "Neighbor count") for value in neighbors}))
    if not neighbors or neighbors[-1] > training_samples:
        raise ValueError("Neighbor counts must fit the nonempty training reference set.")
    return (
        logits,
        neighbors,
        positive_integer(query_chunk_size, "Query chunk size"),
        positive_integer(reference_chunk_size, "Reference chunk size"),
    )


def _exit_agreement(reference, logits, index, neighbors, query_chunk_size, reference_chunk_size, search):
    constant_prediction = reference.uniform_predictions[index]
    if constant_prediction >= 0:
        if not np.isfinite(logits).all():
            raise ValueError("Nearest-neighbor logits must be finite.")
        # Every reference has the same label, so neighbor membership and
        # distance ties cannot change the agreement for any requested k.
        agrees = (logits.argmax(axis=1) == constant_prediction).astype(np.float64)
        return np.broadcast_to(agrees[:, None], (len(logits), len(neighbors)))

    values = np.empty((len(logits), len(neighbors)), dtype=np.float64)
    refs = reference.normalized_logits[index]
    norms = reference.squared_norms[index]
    ref_predictions = reference.predictions[index]
    counts = np.asarray(neighbors)
    for start in range(0, len(logits), query_chunk_size):
        end = min(start + query_chunk_size, len(logits))
        batch = logits[start:end]
        query_predictions = batch.argmax(axis=1)
        normalized = _normalize_rows(batch)
        if search is None:
            nearest = _nearest_rows(normalized, refs, norms, counts[-1], reference_chunk_size)
        else:
            nearest = search(index, normalized, int(counts[-1]), reference_chunk_size)
        matches = ref_predictions[nearest] == query_predictions[:, None]
        values[start:end] = matches.cumsum(axis=1)[:, counts - 1] / counts
    return values


def nn_agreement(
    reference, logits, neighbors, *, query_chunk_size=128, reference_chunk_size=49152, search=None,
):
    """Return [samples, exits] agreement for each k from one exact search per exit."""
    logits, neighbors, query_chunk_size, reference_chunk_size = _check_nn_inputs(
        reference, logits, neighbors, query_chunk_size, reference_chunk_size
    )
    agreement = {k: np.empty(logits.shape[:2], dtype=np.float64) for k in neighbors}
    for index in range(logits.shape[1]):
        values = _exit_agreement(
            reference, logits[:, index, :], index, neighbors, query_chunk_size, reference_chunk_size, search,
        )
        for column, k in enumerate(neighbors):
            agreement[k][:, index] = values[:, column]
    return agreement


def nn_policy_exits(
    reference, logits, policies, *, query_chunk_size=128, reference_chunk_size=49152, search=None,
):
    """Return NN decisions, skipping searches after each row's last pending policy."""
    policies = tuple(policies)
    if not policies or any(policy.strategy != "nearest_neighbor" for policy in policies):
        raise ValueError("Expected one or more nearest-neighbor policies.")
    logits, _, query_chunk_size, reference_chunk_size = _check_nn_inputs(
        reference, logits, [policy.k for policy in policies], query_chunk_size, reference_chunk_size
    )
    samples, exits, _ = logits.shape
    selections = {policy: np.full(samples, exits, dtype=np.int32) for policy in policies}
    for index in range(exits):
        pending = [
            policy for policy, stops in selections.items()
            if policy.threshold < 1 and (stops == exits).any()
        ]
        if not pending:
            break
        active = np.logical_or.reduce([selections[policy] == exits for policy in pending])
        rows = np.flatnonzero(active)
        active_neighbors = tuple(sorted({policy.k for policy in pending}))
        values = _exit_agreement(
            reference, logits[rows, index, :], index, active_neighbors,
            query_chunk_size, reference_chunk_size, search,
        )
        agreement = {k: values[:, column] for column, k in enumerate(active_neighbors)}
        for policy in pending:
            selections_for_policy = selections[policy]
            qualifies = (selections_for_policy[rows] == exits) & (agreement[policy.k] > policy.threshold)
            selections_for_policy[rows[qualifies]] = index
    return selections

