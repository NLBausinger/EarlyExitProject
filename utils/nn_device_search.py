"""Optional exact NN search with Torch device shortlisting and CPU certification."""

from dataclasses import dataclass

import numpy as np
import torch

from utils.early_exit_strategies import positive_integer
from utils.exit_references import _nearest_rows


@dataclass
class DeviceSearchStats:
    queries: int = 0
    accelerated_queries: int = 0
    fallback_queries: int = 0
    ambiguous_queries: int = 0
    staged_exits: int = 0
    staged_bytes: int = 0
    disable_reason: str | None = None


def _score_error_bound(dimensions):
    # Standard float32 dot-product error is gamma_n times sum(abs(q_i * r_i)).
    # We allow a rounding per product and add, plus two extra rounding points.
    # Rounded unit vectors satisfy ||q|| * ||r|| <= 1 + 4u by Cauchy-Schwarz.
    unit_roundoff = float(np.finfo(np.float32).eps) / 2
    operations = 2 * dimensions + 2
    accumulated = operations * unit_roundoff
    if accumulated >= 1:
        return np.inf
    norm_bound = 1 + 4 * unit_roundoff
    dot_bound = accumulated / (1 - accumulated) * norm_bound
    score_bound = 2 * dot_bound
    return score_bound + unit_roundoff * (1 + 2 * (norm_bound + dot_bound))


class NNDeviceSearch:
    """Callable search backend for nn_policy_exits and nn_agreement.

    Use one instance per fitted reference. The caller should keep its normal
    full-precision float32 Torch settings and choose a verified device.
    """

    def __init__(self, reference, device, *, spill=64, max_reference_bytes=2 * 1024**3):
        self.reference = reference
        self.device = torch.device(device)
        self.spill = positive_integer(spill, "Neighbor spill")
        self.max_reference_bytes = positive_integer(max_reference_bytes, "Device reference bytes")
        self.stats = DeviceSearchStats()
        self._staged = {}
        if self.device.type not in ("cpu", "cuda", "privateuseone"):
            self.stats.disable_reason = f"Unsupported Torch device: {self.device.type}."

    def _disable(self, reason):
        self.stats.disable_reason = reason
        self._staged.clear()
        self.stats.staged_bytes = 0
        self.stats.staged_exits = 0

    def _stage_exit(self, index, vectors, norms):
        if index not in self._staged:
            needed = vectors.nbytes + norms.nbytes
            if self.stats.staged_bytes + needed > self.max_reference_bytes:
                return None
            transposed = torch.from_numpy(np.ascontiguousarray(vectors.T)).to(self.device)
            norms_tensor = torch.from_numpy(norms).to(self.device)
            self._staged[index] = transposed, norms_tensor
            self.stats.staged_bytes += needed
            self.stats.staged_exits += 1
        return self._staged[index]

    def _candidates(self, index, queries, vectors, norms, k):
        if self.stats.disable_reason is not None:
            return None
        if torch.get_float32_matmul_precision() != "highest":
            self._disable("Torch float32 matmul precision must be highest.")
            return None
        if self.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
            self._disable("CUDA TensorFloat-32 matmul must be disabled.")
            return None
        try:
            with torch.no_grad():
                staged = self._stage_exit(index, vectors, norms)
                if staged is None:
                    return None
                transposed, norms_tensor = staged
                batch = torch.from_numpy(np.ascontiguousarray(queries)).to(self.device)
                scores = torch.addmm(norms_tensor, batch, transposed, alpha=-2)
                if scores.dtype != torch.float32:
                    self._disable("Device distance scores must be float32.")
                    return None
                count = min(k + self.spill, len(vectors))
                values, indices = torch.topk(scores, count, largest=False, sorted=False)
                return values.cpu().numpy(), indices.cpu().numpy()
        except (RuntimeError, NotImplementedError) as exc:
            self._disable(f"{type(exc).__name__}: {exc}")
            return None

    def __call__(self, exit_index, queries, k, reference_chunk_size):
        """Return training row IDs ordered by distance and then original row."""
        self.stats.queries += len(queries)
        vectors = self.reference.normalized_logits[exit_index]
        norms = self.reference.squared_norms[exit_index]
        nearest = np.empty((len(queries), k), dtype=np.intp)
        if not len(queries):
            return nearest

        candidates = self._candidates(exit_index, queries, vectors, norms, k)
        certified = np.zeros(len(queries), dtype=bool)
        if candidates is not None:
            approx, indices = candidates
            bound = _score_error_bound(vectors.shape[1])
            finite = np.isfinite(approx).all(axis=1)
            if approx.shape[1] == len(vectors):
                certified = finite
            else:
                inner = np.partition(approx, k - 1, axis=1)[:, k - 1]
                outer = approx.max(axis=1).astype(np.float64)
                # Every omitted approximate score is >= outer. Every one of the
                # first k is <= inner. Both scores can err by at most bound.
                certified = finite & (outer - inner > 2 * bound)

            for row in np.flatnonzero(certified):
                rows = indices[row]
                dot = np.einsum("ij,j->i", vectors[rows], queries[row], dtype=np.float64)
                exact = norms[rows] - 2 * dot
                if np.max(np.abs(approx[row] - exact)) > bound:
                    self._disable("Device scores exceeded the float32 rounding error bound.")
                    certified.fill(False)
                    break
                order = np.lexsort((rows, exact))[:k]
                nearest[row] = rows[order]
            self.stats.ambiguous_queries += int((~certified).sum())

        fallback = np.flatnonzero(~certified)
        if len(fallback):
            nearest[fallback] = _nearest_rows(queries[fallback], vectors, norms, k, reference_chunk_size)
        self.stats.fallback_queries += len(fallback)
        self.stats.accelerated_queries += len(queries) - len(fallback)
        return nearest

