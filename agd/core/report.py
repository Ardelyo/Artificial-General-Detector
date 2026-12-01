"""Verdict bands and the user-facing report builder."""

from __future__ import annotations

import math

from agd.core.evalue import reject
from agd.core.evidence import AbstainReason, Band, EvidenceItem, Modality, Report

DISCLAIMER = (
    "Probabilistic evidence for human review; not proof of origin. "
    "AGD never certifies content as human-made without verified provenance."
)
ELEVATED_THRESHOLD = 4.0
SINGLE_ITEM_LIMITATION = "Single item: decision-grade evidence requires accumulation across units"
# Ledger products of e-values can overflow to inf, which pydantic serializes as null in JSON
# (making the strongest evidence look like "no value"), so reported e-values are capped here.
E_VALUE_CAP = 1e300


def band_for(e_value: float | None, alpha_triage: float, alpha_decision: float) -> Band:
    """Map a combined e-value to a verdict band.

    Thresholds are exactly 1/alpha_decision (strong) and 1/alpha_triage (AI evidence); an
    e-value of at least ELEVATED_THRESHOLD is merely elevated. `None` means abstained.
    """
    if not (0.0 < alpha_decision <= alpha_triage < 1.0):
        raise ValueError("alphas must satisfy 0 < alpha_decision <= alpha_triage < 1")
    if e_value is None:
        return Band.ABSTAINED
    if math.isnan(e_value):
        raise ValueError("e_value must not be NaN")
    if reject(e_value, alpha_decision):
        return Band.STRONG_AI_EVIDENCE
    if reject(e_value, alpha_triage):
        return Band.AI_EVIDENCE
    if e_value >= ELEVATED_THRESHOLD:
        return Band.ELEVATED
    return Band.NO_EVIDENCE


def build_report(
    *,
    job_id: str,
    content_sha256: str,
    modality: Modality,
    domain: str,
    evidence: list[EvidenceItem],
    e_value: float | None,
    abstain_reasons: list[AbstainReason],
    versions: dict[str, str],
    alpha_triage: float = 1e-2,
    alpha_decision: float = 1e-4,
    limitations: list[str] | None = None,
) -> Report:
    """Assemble a Report; the band is derived from `e_value` (None means abstained)."""
    band = band_for(e_value, alpha_triage, alpha_decision)
    if e_value is None and not abstain_reasons:
        raise ValueError("an abstained report (e_value is None) requires abstain_reasons")
    out_limitations = list(limitations) if limitations is not None else []
    reported_e: float | None = None
    if e_value is not None:
        reported_e = min(e_value, E_VALUE_CAP)
        if SINGLE_ITEM_LIMITATION not in out_limitations:
            out_limitations.append(SINGLE_ITEM_LIMITATION)
    return Report(
        job_id=job_id,
        content_sha256=content_sha256,
        modality=modality,
        domain=domain,
        band=band,
        e_value=reported_e,
        alpha_triage=alpha_triage,
        alpha_decision=alpha_decision,
        evidence=evidence,
        abstain_reasons=abstain_reasons,
        limitations=out_limitations,
        disclaimer=DISCLAIMER,
        versions=versions,
    )
