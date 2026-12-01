"""Abstention: kNN out-of-distribution detector and the abstention policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from agd.core.evidence import AbstainReason, ExpertOutput, Modality

if TYPE_CHECKING:  # calibration.py imports this module; never import it at runtime
    from agd.core.calibration import HumanNullCalibrator


def _sq_dists(queries: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, shape (len(queries), len(reference))."""
    q2 = np.sum(queries * queries, axis=1)[:, None]
    r2 = np.sum(reference * reference, axis=1)[None, :]
    return np.maximum(q2 + r2 - 2.0 * (queries @ reference.T), 0.0)


class KnnOOD:
    """Flags points whose k-th nearest-neighbour distance to a reference set is unusually large."""

    def __init__(self, reference: np.ndarray, k: int, quantile: float, threshold: float) -> None:
        self.reference = reference
        self.k = k
        self.quantile = quantile
        self.threshold = threshold

    @classmethod
    def fit(
        cls,
        reference: Sequence[Sequence[float]],
        k: int = 10,
        quantile: float = 0.99,
        max_reference: int = 2000,
    ) -> KnnOOD:
        ref = np.asarray(reference, dtype=float)
        if ref.ndim != 2 or ref.shape[0] == 0 or ref.shape[1] == 0:
            raise ValueError("reference must be a non-empty 2-D array")
        if not np.all(np.isfinite(ref)):
            raise ValueError("reference must contain only finite values")
        if max_reference < 1:
            raise ValueError("max_reference must be >= 1")
        ref = np.ascontiguousarray(ref[:max_reference])
        if k < 1 or k >= len(ref):
            raise ValueError("k must satisfy 1 <= k < len(reference)")
        if not 0.0 < quantile <= 1.0:
            raise ValueError("quantile must be in (0, 1]")
        sq = _sq_dists(ref, ref)
        np.fill_diagonal(sq, np.inf)  # leave-one-out: a point is not its own neighbour
        kth = np.sqrt(np.partition(sq, k - 1, axis=1)[:, k - 1])
        threshold = float(np.quantile(kth, quantile))
        return cls(ref, k, float(quantile), threshold)

    def distance(self, x: Sequence[float]) -> float:
        q = np.asarray(x, dtype=float)
        if q.ndim != 1 or q.shape[0] != self.reference.shape[1]:
            raise ValueError(
                f"query must be 1-D with dimension {self.reference.shape[1]}, got shape {q.shape}"
            )
        if not np.all(np.isfinite(q)):
            raise ValueError("query must contain only finite values")
        sq = _sq_dists(q[None, :], self.reference)[0]
        return float(np.sqrt(np.partition(sq, self.k - 1)[self.k - 1]))

    def is_ood(self, x: Sequence[float]) -> bool:
        return self.distance(x) > self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference.tolist(),
            "k": int(self.k),
            "quantile": float(self.quantile),
            "threshold": float(self.threshold),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KnnOOD:
        ref = np.ascontiguousarray(np.asarray(d["reference"], dtype=float))
        if ref.ndim != 2 or ref.shape[0] == 0:
            raise ValueError("reference must be a non-empty 2-D array")
        return cls(ref, int(d["k"]), float(d["quantile"]), float(d["threshold"]))


_DEFAULT_MIN_UNITS: dict[Modality, int] = {Modality.TEXT: 150}


class AbstentionPolicy:
    """Decides whether an expert output must abstain instead of producing evidence."""

    def __init__(self, min_units: Mapping[Modality, int] | None = None) -> None:
        self.min_units: dict[Modality, int] = dict(
            _DEFAULT_MIN_UNITS if min_units is None else min_units
        )

    def min_units_for(self, modality: Modality) -> int:
        """The policy's minimum unit count for a modality (1 when none is configured)."""
        return self.min_units.get(modality, 1)

    def check(
        self,
        modality: Modality,
        output: ExpertOutput,
        calibrator: HumanNullCalibrator | None,
    ) -> AbstainReason | None:
        if calibrator is None:
            return AbstainReason.UNCALIBRATED_DOMAIN
        # The calibrator may have been fitted on a stricter filter; never score below it.
        required = max(self.min_units_for(modality), getattr(calibrator, "min_units", 1))
        if output.n_units < required:
            return AbstainReason.TOO_SHORT
        ood = calibrator.ood
        if ood is not None and output.embedding is not None and ood.is_ood(output.embedding):
            return AbstainReason.OUT_OF_DISTRIBUTION
        return None
