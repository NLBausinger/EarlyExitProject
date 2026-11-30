"""Metrics for retrospectively selected exit positions."""

import numpy as np


def _prediction_inputs(labels, predictions):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Labels must be a nonempty vector.")
    if predictions.ndim != 2 or predictions.shape[0] != labels.size or predictions.shape[1] == 0:
        raise ValueError("Predictions must have shape (samples, exits), with final last.")
    if labels.dtype.kind not in "iu" or predictions.dtype.kind not in "iu":
        raise ValueError("Labels and predictions must contain integer class indices.")
    return labels, predictions


def oracle_exits(labels, predictions):
    """Return the zero-based earliest correct exit or -1 if every exit is wrong."""
    labels, predictions = _prediction_inputs(labels, predictions)
    correct = predictions == labels[:, None]
    return np.where(correct.any(axis=1), correct.argmax(axis=1), -1)


def summarize(labels, predictions, selected, compute_costs, full_cost, *, oracle=None):
    """Aggregate a policy's results against an oracle using the same predictions.

    Selected exits use zero-based indices into predictions, including final.
    A supplied oracle must come from oracle_exits for these inputs. Reported
    depths are one-based. Rates use every image unless their keys end in
    _given_oracle. Unavailable means and conditional rates are None.
    Oracle compute applies the same cost profile and charges fallback when
    no correct oracle exit exists.
    """
    labels, predictions = _prediction_inputs(labels, predictions)
    sample_count, exit_count = predictions.shape
    selected = np.asarray(selected)
    if (selected.shape != labels.shape or selected.dtype.kind not in "iu"
            or np.any(selected < 0) or np.any(selected >= exit_count)):
        raise ValueError("Selected exits must be valid integer columns in predictions.")

    costs = np.asarray(compute_costs, dtype=float)
    if (costs.shape != (exit_count,) or not np.isfinite(costs).all()
            or np.any(costs < 0) or np.any(np.diff(costs) < 0)
            or not np.isfinite(full_cost) or full_cost <= 0):
        raise ValueError("Expected finite cumulative exit costs and a positive full cost.")

    earliest = (oracle_exits(labels, predictions) if oracle is None
                else np.asarray(oracle))
    if (earliest.shape != labels.shape or earliest.dtype.kind not in "iu"
            or np.any(earliest < -1) or np.any(earliest >= exit_count)):
        raise ValueError("Oracle exits must be valid integer columns or -1.")

    final = exit_count - 1
    actual_correct = predictions[np.arange(sample_count), selected] == labels
    final_correct = predictions[:, final] == labels
    early = selected != final
    available = earliest >= 0
    available_count = int(available.sum())
    signed_distance = selected.astype(np.int64) - earliest.astype(np.int64)
    oracle_selected = np.where(available, earliest, final)
    mean_compute = float(costs[selected].mean())
    oracle_mean_compute = float(costs[oracle_selected].mean())

    result = {
        "sample_count": sample_count,
        "accuracy": float(actual_correct.mean()),
        "final_classifier_accuracy": float(final_correct.mean()),
        "accuracy_difference": (int(actual_correct.sum()) - int(final_correct.sum())) / sample_count,
        "early_exit_rate": float(early.mean()),
        "final_fallback_rate": float((~early).mean()),
        "early_exit_accuracy": float(actual_correct[early].mean()) if early.any() else None,
        "early_exit_count": int(early.sum()),
        "final_fallback_count": int((~early).sum()),
        "mean_exit_index": float(selected.mean() + 1),
        "mean_compute_cost": mean_compute,
        "total_compute_cost": float(costs[selected].sum()),
        "compute_ratio": mean_compute / float(full_cost),
        "compute_savings": 1 - mean_compute / float(full_cost),
        "oracle_accuracy": available_count / sample_count,
        "oracle_available_rate": available_count / sample_count,
        "oracle_available_count": available_count,
        "mean_oracle_exit": float(earliest[available].mean() + 1) if available_count else None,
        "mean_oracle_compute_cost": oracle_mean_compute,
        "oracle_compute_ratio": oracle_mean_compute / float(full_cost),
        "oracle_compute_savings": 1 - oracle_mean_compute / float(full_cost),
        "mean_exit_distance": float(signed_distance[available].mean()) if available_count else None,
        "both_correct_count": int((actual_correct & final_correct).sum()),
        "strategy_only_correct_count": int((actual_correct & ~final_correct).sum()),
        "final_only_correct_count": int((~actual_correct & final_correct).sum()),
        "both_incorrect_count": int((~actual_correct & ~final_correct).sum()),
        "no_correct_oracle_exit_count": sample_count - available_count,
        "no_correct_oracle_exit_rate": (sample_count - available_count) / sample_count,
    }

    categories = {
        "underthinking": available & (signed_distance < 0),
        "optimal_exit": available & (signed_distance == 0),
        "soft_overthinking": available & (signed_distance > 0) & actual_correct,
        "hard_overthinking": available & (signed_distance > 0) & ~actual_correct,
    }
    for name, mask in categories.items():
        count = int(mask.sum())
        result[f"{name}_count"] = count
        result[f"{name}_rate"] = count / sample_count
        result[f"{name}_rate_given_oracle"] = count / available_count if available_count else None
        result[f"{name}_mean_exit_distance"] = float(signed_distance[mask].mean()) if count else None

    return result

