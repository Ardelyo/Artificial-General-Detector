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
