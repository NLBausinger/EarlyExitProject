"""Stopping policies over ordered intermediate predictions."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


def probability(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not 0 <= value <= 1
    ):
        raise ValueError("A probability threshold must be in [0, 1].")
    return float(value)


def positive_integer(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


@dataclass(frozen=True)
class Policy:
    """An operating point, with optional per-exit thresholds for E2CM."""

    strategy: str
    threshold: float | tuple[float, ...] | None = None
    patience: int | None = None
    k: int | None = None

    def __post_init__(self):
        if self.strategy == "patience":
            if self.threshold is not None or self.k is not None:
                raise ValueError("Patience accepts only a streak length.")
            streak = positive_integer(self.patience, "Patience")
            if streak < 2:
                raise ValueError("Patience must require at least two matching exits.")
            object.__setattr__(self, "patience", streak)
            return

        if self.strategy not in ("confidence", "hybrid", "e2cm", "nearest_neighbor"):
            raise ValueError(f"Unknown early-exit strategy: {self.strategy!r}.")
        if self.patience is not None:
            raise ValueError("Only the patience strategy accepts a streak length.")
        if self.strategy == "nearest_neighbor":
            object.__setattr__(self, "k", positive_integer(self.k, "Neighbor count"))
        elif self.k is not None:
            raise ValueError("Only the nearest-neighbor strategy accepts a neighbor count.")

        if self.strategy == "e2cm" and isinstance(self.threshold, (tuple, list)):
            if not self.threshold:
                raise ValueError("E2CM per-exit thresholds must contain at least one value.")
            threshold = tuple(probability(value) for value in self.threshold)
        else:
            threshold = probability(self.threshold)
        if self.strategy in ("confidence", "hybrid") and threshold == 0:
            raise ValueError("Confidence thresholds must be in (0, 1].")
        object.__setattr__(self, "threshold", threshold)


def select_exits(policy, predictions, scores=None):
    """Return zero-based stop indices. The number of intermediate heads means final."""
    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.dtype.kind not in "iu":
        raise ValueError("Intermediate predictions must be an integer [samples, exits] matrix.")
    samples, exits = predictions.shape
    if policy.strategy == "patience":
        selected = np.full(samples, exits, dtype=np.int32)
        streak = np.ones(samples, dtype=np.int32)
        for index in range(1, exits):
            streak = np.where(predictions[:, index] == predictions[:, index - 1], streak + 1, 1)
            first_match = (selected == exits) & (streak >= policy.patience)
            selected[first_match] = index
        return selected

    scores = np.asarray(scores)
    if (
        scores.shape != predictions.shape
        or scores.dtype.kind not in "fiu"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Policy scores must be finite and match the prediction matrix.")
    if isinstance(policy.threshold, tuple) and len(policy.threshold) != exits:
        raise ValueError("E2CM needs one threshold per intermediate exit.")
    if policy.strategy == "hybrid":
        if exits != 2:
            raise ValueError("Hybrid routing requires exactly two intermediate heads.")
        # A confident first head stops immediately. Otherwise both heads must agree.
        fallback = np.where(predictions[:, 0] == predictions[:, 1], 1, 2)
        return np.where(scores[:, 0] >= policy.threshold, 0, fallback).astype(np.int32)
    if not exits:
        return np.full(samples, exits, dtype=np.int32)
    if policy.strategy == "confidence":
        qualifies = scores >= policy.threshold
    else:
        qualifies = scores > policy.threshold
    return np.where(qualifies.any(axis=1), qualifies.argmax(axis=1), exits).astype(np.int32)


def apply_policy(policy, predictions, final_predictions, scores=None):
    """Return selected exit indices and one class prediction per sample."""
    predictions = np.asarray(predictions)
    final_predictions = np.asarray(final_predictions)
    selected = select_exits(policy, predictions, scores)
    if final_predictions.shape != selected.shape or final_predictions.dtype.kind not in "iu":
        raise ValueError("Final predictions must contain one integer per sample.")
    result = final_predictions.astype(np.intp, copy=True)
    early_rows = np.flatnonzero(selected < predictions.shape[1])
    result[early_rows] = predictions[early_rows, selected[early_rows]]
    return selected, result

