import pytest

from agd.eval.metrics import auroc, bootstrap_ci, tpr_at_fpr


def test_auroc_known_values():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_auroc_ties_match_bruteforce():
    labels = [0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.5, 0.5, 0.5, 0.9, 0.1, 0.3]
    pos = [s for lab, s in zip(labels, scores, strict=True) if lab == 1]
    neg = [s for lab, s in zip(labels, scores, strict=True) if lab == 0]
    brute = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    assert auroc(labels, scores) == pytest.approx(brute)


@pytest.mark.parametrize("labels", [[0, 0], [1, 1]])
def test_auroc_requires_both_classes(labels):
    with pytest.raises(ValueError):
        auroc(labels, [0.1, 0.2])


def test_tpr_at_fpr():
    labels = [0] * 100 + [1] * 10
    scores = [i / 100 for i in range(100)] + [0.995] * 5 + [0.5] * 5
    assert tpr_at_fpr(labels, scores, 0.01) == 0.5


@pytest.mark.parametrize("fpr", [-0.1, 1.0, 1.5])
def test_tpr_at_fpr_validates_fpr(fpr):
    with pytest.raises(ValueError):
        tpr_at_fpr([0, 1], [0.1, 0.9], fpr)


def test_tpr_at_fpr_requires_both_classes():
    with pytest.raises(ValueError):
        tpr_at_fpr([0, 0], [0.1, 0.9], 0.01)


def test_bootstrap_ci_contains_point():
    labels = [0] * 50 + [1] * 50
    scores = [i / 100 for i in range(100)]
    lo, hi = bootstrap_ci(auroc, labels, scores, n_boot=200)
    assert lo <= auroc(labels, scores) <= hi


def test_bootstrap_ci_deterministic_and_seed_sensitive():
    labels = [0] * 40 + [1] * 40
    scores = [((i * 37) % 101) / 100 for i in range(80)]
    a = bootstrap_ci(auroc, labels, scores, n_boot=100, seed=3)
    b = bootstrap_ci(auroc, labels, scores, n_boot=100, seed=3)
    c = bootstrap_ci(auroc, labels, scores, n_boot=100, seed=4)
    assert a == b
    assert a != c


def test_bootstrap_ci_resamples_keep_both_classes():
    seen = []

    def metric(labels, scores):
        seen.append(set(labels))
        return auroc(labels, scores)

    bootstrap_ci(metric, [0] * 9 + [1], [0.1] * 9 + [0.9], n_boot=50)
    assert all(s == {0, 1} for s in seen)


@pytest.mark.parametrize("kwargs", [{"level": 0.0}, {"level": 1.0}, {"n_boot": 0}])
def test_bootstrap_ci_validates(kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci(auroc, [0, 1], [0.1, 0.9], **kwargs)


# ---- Clopper-Pearson upper bound -------------------------------------------------------------

import math

from agd.eval.metrics import clopper_pearson_upper


def _brute_upper(k, n, alpha=0.05):
    """Reference: bisection on the exact binomial CDF computed with math.comb."""
    def cdf(p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
    lo, hi = k / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) > alpha / 2:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def test_clopper_pearson_zero_of_100():
    assert clopper_pearson_upper(0, 100) == pytest.approx(1 - 0.025 ** (1 / 100), rel=1e-9)
    assert clopper_pearson_upper(0, 100) == pytest.approx(0.0362, abs=1e-4)


@pytest.mark.parametrize("k,n", [(5, 100), (1, 10), (17, 300), (50, 100), (99, 100)])
def test_clopper_pearson_matches_brute_force(k, n):
    assert clopper_pearson_upper(k, n) == pytest.approx(_brute_upper(k, n), abs=1e-9)


def test_clopper_pearson_known_value_and_edges():
    assert clopper_pearson_upper(5, 100) == pytest.approx(0.1128, abs=1e-3)
    assert clopper_pearson_upper(100, 100) == 1.0
    assert clopper_pearson_upper(0, 100, confidence=0.90) < clopper_pearson_upper(0, 100)
    big = clopper_pearson_upper(3, 200_000)
    assert 3 / 200_000 < big < 1e-4


@pytest.mark.parametrize("k,n,conf", [(-1, 10, 0.95), (11, 10, 0.95), (0, 0, 0.95),
                                      (1, 10, 0.0), (1, 10, 1.0), (1.5, 10, 0.95)])
def test_clopper_pearson_rejects_bad_input(k, n, conf):
    with pytest.raises((ValueError, TypeError)):
        clopper_pearson_upper(k, n, confidence=conf)
