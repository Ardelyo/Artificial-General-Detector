"""Evaluation metrics: AUROC, TPR at fixed FPR, and stratified percentile bootstrap CIs.

Labels are 0 (human, negative) and 1 (AI, positive); a higher score means "more AI". Every
function validates its input and raises ``ValueError`` rather than returning a degenerate value.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def _validate(labels: Sequence[int], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("labels and scores must be 1-D sequences of equal length")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be 0 (negative) or 1 (positive)")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must all be finite")
    y = y.astype(int)
    if not (np.any(y == 1) and np.any(y == 0)):
        raise ValueError("both classes (0 and 1) must be present")
    return y, s


def _average_ranks(s: np.ndarray) -> np.ndarray:
    """1-based ranks with ties given the average rank; O(n log n)."""
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg = upper - (counts - 1) / 2.0
    return avg[inverse]


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve (Mann-Whitney U statistic, ties count 0.5)."""
    y, s = _validate(labels, scores)
    ranks = _average_ranks(s)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def tpr_at_fpr(labels: Sequence[int], scores: Sequence[float], fpr: float) -> float:
    """TPR at the threshold set by the ``(1 - fpr)`` quantile of the negative-class scores.

    The threshold uses numpy's default linear interpolation; a positive counts only when its
    score is strictly greater than the threshold.
    """
    if not 0.0 <= fpr < 1.0:
        raise ValueError(f"fpr must satisfy 0 <= fpr < 1, got {fpr!r}")
    y, s = _validate(labels, scores)
    threshold = float(np.quantile(s[y == 0], 1.0 - fpr))
    return float(np.mean(s[y == 1] > threshold))


def bootstrap_ci(
    metric: Callable[[Sequence[int], Sequence[float]], float],
    labels: Sequence[int],
    scores: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI, resampling each class separately (both always present)."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must satisfy 0 < level < 1, got {level!r}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}")
    y, s = _validate(labels, scores)
    rng = np.random.default_rng(seed)
    pos = s[y == 1]
    neg = s[y == 0]
    boot_labels = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
    values = np.empty(n_boot)
    for b in range(n_boot):
        bp = pos[rng.integers(0, len(pos), len(pos))]
        bn = neg[rng.integers(0, len(neg), len(neg))]
        values[b] = metric(boot_labels, np.concatenate([bp, bn]))
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(values, [tail, 1.0 - tail])
    return float(lo), float(hi)
