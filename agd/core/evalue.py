"""E-value math: conformal p-values, the p-to-e calibrator, and e-value combiners.

All functions are pure and use only the standard library.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence

# Below this |ln p| the closed-form calibrator suffers catastrophic cancellation
# (0/0-like), so a Taylor series in x = ln p is used instead.
_SERIES_THRESHOLD = 1e-2
_SERIES_TERMS = 12


def _check_calibration(human_scores_sorted: Sequence[float]) -> int:
    n = len(human_scores_sorted)
    if n == 0:
        raise ValueError("human_scores_sorted must be non-empty")
    return n


def conformal_p_value(score: float, human_scores_sorted: Sequence[float]) -> float:
    """Marginal conformal p-value: (1 + #{h >= score}) / (n + 1).

    `human_scores_sorted` must be sorted ascending (not verified, for speed).
    """
    n = _check_calibration(human_scores_sorted)
    if math.isnan(score):
        raise ValueError("score must not be NaN")
    count_ge = n - bisect_left(human_scores_sorted, score)
    return (1 + count_ge) / (n + 1)


def conditional_p_value(
    score: float, human_scores_sorted: Sequence[float], delta: float
) -> float:
    """Calibration-conditional p-value: marginal p plus a DKW margin, capped at 1."""
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must be in (0, 1)")
    n = _check_calibration(human_scores_sorted)
    p = conformal_p_value(score, human_scores_sorted)
    return min(1.0, p + math.sqrt(math.log(1.0 / delta) / (2.0 * n)))


def p_to_e(p: float) -> float:
    """Mixture calibrator: (1 - p + p ln p) / (p (ln p)^2), with e(1) = 1/2 (the limit)."""
    if not (0.0 < p <= 1.0):  # also rejects NaN
        raise ValueError("p must be in (0, 1]")
    if p == 1.0:
        return 0.5
    x = math.log(p)
    if -x < _SERIES_THRESHOLD:
        # e = exp(-x) * sum_{k>=2} (k-1)/k! * x^(k-2), from expanding 1 - e^x + x e^x.
        total = 0.0
        for k in range(_SERIES_TERMS, 1, -1):
            total = total * x + (k - 1) / math.factorial(k)
        return math.exp(-x) * total
    return (1.0 - p + p * x) / (p * x * x)


def combine_mean(e_values: Sequence[float]) -> float:
    """Arithmetic mean of e-values (valid under arbitrary dependence)."""
    if len(e_values) == 0:
        raise ValueError("e_values must be non-empty")
    return math.fsum(e_values) / len(e_values)


def combine_product(e_values: Sequence[float]) -> float:
    """Product of e-values (valid for independent / sequentially-formed e-values)."""
    if len(e_values) == 0:
        raise ValueError("e_values must be non-empty")
    return math.prod(e_values)


def reject(e_value: float, alpha: float) -> bool:
    """Ville/Markov rejection rule: reject the null iff e >= 1/alpha."""
    return e_value >= 1.0 / alpha
