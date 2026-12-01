import math

import pytest

from agd.core.evidence import AbstainReason, Band, Modality
from agd.core.report import (
    DISCLAIMER,
    E_VALUE_CAP,
    SINGLE_ITEM_LIMITATION,
    band_for,
    build_report,
)


def _build(**overrides):
    kwargs = {
        "job_id": "j",
        "content_sha256": "0" * 64,
        "modality": Modality.TEXT,
        "domain": "d",
        "evidence": [],
        "e_value": 6.9,
        "abstain_reasons": [],
        "versions": {},
    }
    kwargs.update(overrides)
    return build_report(**kwargs)


@pytest.mark.parametrize(
    "e,band",
    [
        (None, Band.ABSTAINED),
        (0.5, Band.NO_EVIDENCE),
        (3.99, Band.NO_EVIDENCE),
        (4.0, Band.ELEVATED),
        (100.0, Band.AI_EVIDENCE),
        (9999.0, Band.AI_EVIDENCE),
        (10000.0, Band.STRONG_AI_EVIDENCE),
    ],
)
def test_band_thresholds(e, band):
    assert band_for(e, 1e-2, 1e-4) == band


def test_band_for_infinity_is_strong():
    assert band_for(float("inf"), 1e-2, 1e-4) == Band.STRONG_AI_EVIDENCE


def test_band_for_nan_raises():
    with pytest.raises(ValueError):
        band_for(float("nan"), 1e-2, 1e-4)


@pytest.mark.parametrize(
    "triage,decision",
    [(1e-4, 1e-2), (0.0, 1e-4), (1e-2, 0.0), (1.0, 1e-4), (1e-2, 1.0), (-0.1, 1e-4)],
)
def test_band_for_invalid_alphas_raise(triage, decision):
    with pytest.raises(ValueError):
        band_for(5.0, triage, decision)


def test_band_for_equal_alphas_allowed():
    assert band_for(100.0, 1e-2, 1e-2) == Band.STRONG_AI_EVIDENCE


def test_build_report_abstained_and_disclaimer():
    r = build_report(
        job_id="j",
        content_sha256="0" * 64,
        modality=Modality.TEXT,
        domain="text:id:formal",
        evidence=[],
        e_value=None,
        abstain_reasons=[AbstainReason.UNCALIBRATED_DOMAIN],
        versions={},
    )
    assert r.band == Band.ABSTAINED and r.disclaimer == DISCLAIMER
    assert DISCLAIMER == (
        "Probabilistic evidence for human review; not proof of origin. "
        "AGD never certifies content as human-made without verified provenance."
    )


def test_build_report_adds_single_item_limitation():
    r = _build()
    assert r.band == Band.ELEVATED and SINGLE_ITEM_LIMITATION in r.limitations


def test_abstained_report_has_no_single_item_limitation():
    r = _build(e_value=None, abstain_reasons=[AbstainReason.TOO_SHORT])
    assert SINGLE_ITEM_LIMITATION not in r.limitations


def test_abstained_without_reasons_raises():
    with pytest.raises(ValueError):
        _build(e_value=None, abstain_reasons=[])


def test_limitations_copied_not_mutated_and_not_duplicated():
    caller = ["custom"]
    r = _build(limitations=caller)
    assert caller == ["custom"]
    assert r.limitations == ["custom", SINGLE_ITEM_LIMITATION]
    r2 = _build(limitations=[SINGLE_ITEM_LIMITATION])
    assert r2.limitations.count(SINGLE_ITEM_LIMITATION) == 1


def test_infinite_e_value_is_clamped_and_serializes():
    r = _build(e_value=float("inf"))
    assert r.e_value == E_VALUE_CAP == 1e300
    assert r.band == Band.STRONG_AI_EVIDENCE
    dumped = r.model_dump_json()
    assert "1e+300" in dumped
    assert '"e_value":null' not in dumped


def test_large_finite_e_value_clamped():
    r = _build(e_value=1e305)
    assert r.e_value == E_VALUE_CAP
    assert math.isfinite(r.e_value)


def test_alphas_recorded_on_report():
    r = _build(alpha_triage=0.05, alpha_decision=0.001)
    assert (r.alpha_triage, r.alpha_decision) == (0.05, 0.001)
