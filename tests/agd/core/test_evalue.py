import math
import random

import pytest

from agd.core.evalue import (
    combine_mean,
    combine_product,
    conditional_p_value,
    conformal_p_value,
    p_to_e,
    reject,
)

H = sorted(float(i) for i in range(1, 200))  # n = 199


def test_conformal_p_bounds():
    assert conformal_p_value(1e9, H) == pytest.approx(1 / 200)
    assert conformal_p_value(-1e9, H) == 1.0
    assert conformal_p_value(150.0, H) == pytest.approx((1 + 50) / 200)


def test_conditional_p_adds_dkw_margin():
    eps = math.sqrt(math.log(1 / 1e-3) / (2 * 199))
    assert conditional_p_value(1e9, H, 1e-3) == pytest.approx(1 / 200 + eps)
    assert conditional_p_value(-1e9, H, 1e-3) == 1.0


@pytest.mark.parametrize(
    "p,e",
    [(1.0, 0.5), (0.5, 0.6387), (0.1, 1.2632), (0.01, 4.4510), (0.001, 20.7911), (0.0001, 117.7619)],
)
def test_mixture_calibrator_reference_values(p, e):
    assert p_to_e(p) == pytest.approx(e, abs=1e-4)


def test_p_to_e_rejects_invalid():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            p_to_e(bad)


def test_e_value_validity_under_human_null():
    rng = random.Random(0)
    cal = sorted(rng.gauss(0, 1) for _ in range(2000))
    es = [p_to_e(conformal_p_value(rng.gauss(0, 1), cal)) for _ in range(20000)]
    assert sum(es) / len(es) <= 1.02


def test_combiners_and_reject():
    assert combine_mean([2.0, 4.0]) == 3.0
    assert combine_product([2.0, 4.0]) == 8.0
    assert reject(100.0, 1e-2) and not reject(99.9, 1e-2)
    with pytest.raises(ValueError):
        combine_mean([])


def test_combine_product_empty_raises():
    with pytest.raises(ValueError):
        combine_product([])


@pytest.mark.parametrize("p", [0.9999999, 1 - 1e-12, 1 - 1e-4, 0.999, 0.99])
def test_p_to_e_finite_and_continuous_near_one(p):
    e = p_to_e(p)
    assert math.isfinite(e)
    assert e == pytest.approx(0.5, abs=0.01)
    assert e == pytest.approx(0.5, abs=(1 - p))  # slope of calibrator near 1 is O(1)


def test_p_to_e_series_matches_exact_at_switchover():
    # values straddling the series/exact boundary (x = ln p ~ 1e-2) must agree closely
    for p in (1 - 9e-3, 1 - 1.1e-2, 1 - 5e-2):
        lp = math.log(p)
        exact = (1 - p + p * lp) / (p * lp * lp)
        assert p_to_e(p) == pytest.approx(exact, rel=1e-6)


def test_p_to_e_tiny_p_finite():
    assert math.isfinite(p_to_e(1e-300))


@pytest.mark.parametrize("delta", [0.0, 1.0, -0.1, 1.5])
def test_conditional_p_rejects_invalid_delta(delta):
    with pytest.raises(ValueError):
        conditional_p_value(1.0, H, delta)


def test_p_values_reject_empty_calibration():
    with pytest.raises(ValueError):
        conformal_p_value(1.0, [])
    with pytest.raises(ValueError):
        conditional_p_value(1.0, [], 0.01)
