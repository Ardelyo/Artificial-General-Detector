"""The analysis pipeline: payload -> expert evidence -> calibrated e-values -> Report."""

from __future__ import annotations

import hashlib
import logging

from agd.core.abstention import AbstentionPolicy
from agd.core.calibration import CalibrationStore, HumanNullCalibrator
from agd.core.evalue import p_to_e
from agd.core.evidence import AbstainReason, EvidenceItem, Modality, Report
from agd.core.ledger import EvidenceLedger
from agd.core.report import build_report
from agd.experts.base import Expert
from agd.experts.registry import ExpertRegistry
from agd.experts.text_normalize import NORMALIZATION_VERSION, normalize_text
from agd.gateway.settings import Settings

logger = logging.getLogger(__name__)


def max_e_limitation(calibrator: HumanNullCalibrator) -> str:
    """The largest e-value one item can reach with this calibration, stated for the reader."""
    n = len(calibrator.scores)
    max_e = p_to_e(1.0 / (n + 1))
    return (
        f"Max attainable single-item E with this calibration (n={n}) is {max_e:.3g}; "
        "AI_EVIDENCE needs n >= 8111 and STRONG_AI_EVIDENCE requires accumulation across units"
    )


def _matching_calibrator(
    expert: Expert, output_expert_id: str, output_version: str, store: CalibrationStore,
    domain: str,
) -> HumanNullCalibrator | None:
    """The stored calibrator, or None when it was fitted for another expert id or version.

    A new expert version may score differently, so an old calibration is never reused for it:
    the domain is then treated as uncalibrated.
    """
    calibrator = store.get(expert.expert_id, domain)
    if calibrator is None:
        return None
    expected = (calibrator.expert_id, calibrator.expert_version)
    if expected != (expert.expert_id, expert.version) or expected != (
        output_expert_id,
        output_version,
    ):
        logger.warning(
            "calibration for %s@%s in domain %r does not match expert %s@%s (output %s@%s); "
            "treating the domain as uncalibrated",
            calibrator.expert_id,
            calibrator.expert_version,
            domain,
            expert.expert_id,
            expert.version,
            output_expert_id,
            output_version,
        )
        return None
    return calibrator


def _run_expert(
    expert: Expert,
    payload: bytes | str,
    *,
    modality: Modality,
    domain: str,
    store: CalibrationStore,
    policy: AbstentionPolicy,
    versions: dict[str, str],
    limitations: list[str],
) -> EvidenceItem:
    """Produce one evidence item. Never raises: any failure becomes an EXPERT_ERROR item."""
    try:
        output = expert.analyze(payload)
        calibrator = _matching_calibrator(
            expert, output.expert_id, output.expert_version, store, domain
        )
        if calibrator is not None:
            versions[f"calibration:{expert.expert_id}:{domain}"] = calibrator.corpus_id
            versions[f"calibration_sha256:{expert.expert_id}:{domain}"] = (
                calibrator.content_sha256
            )
        reason = policy.check(modality, output, calibrator)
        p_value = e_value = None
        p_mode = None
        if reason is None:
            assert calibrator is not None  # check() abstains when there is no calibrator
            p_value, e_value = calibrator.evaluate(output.raw_score, "marginal")
            p_mode = "marginal"
            limitation = max_e_limitation(calibrator)
            if limitation not in limitations:
                limitations.append(limitation)
        return EvidenceItem(
            expert_id=expert.expert_id,
            expert_version=expert.version,
            domain=domain,
            raw_score=output.raw_score,
            p_value=p_value,
            e_value=e_value,
            abstained=reason,
            features=output.features,
            segments=output.segments,
            p_mode=p_mode,
        )
    except Exception:
        # The exception text is deliberately kept out of the report (it may leak internals).
        logger.warning("expert %r failed", expert.expert_id, exc_info=True)
        return EvidenceItem(
            expert_id=expert.expert_id,
            expert_version=expert.version,
            domain=domain,
            raw_score=None,
            p_value=None,
            e_value=None,
            abstained=AbstainReason.EXPERT_ERROR,
        )


def analyze_payload(
    payload: bytes | str,
    *,
    modality: Modality,
    domain: str,
    registry: ExpertRegistry,
    store: CalibrationStore,
    settings: Settings,
    policy: AbstentionPolicy | None = None,
    limitations: list[str] | None = None,
) -> Report:
    """Analyze one payload. `limitations` are caller-supplied notes put first in the report."""
    policy = policy if policy is not None else AbstentionPolicy()
    versions: dict[str, str] = {}
    out_limitations: list[str] = list(limitations) if limitations is not None else []
    if modality == Modality.TEXT:
        text = payload if isinstance(payload, str) else payload.decode("utf-8", errors="replace")
        payload = normalize_text(text)
        digest_input = payload.encode("utf-8", errors="surrogatepass")
        versions["normalization"] = NORMALIZATION_VERSION
    elif isinstance(payload, str):
        digest_input = payload.encode("utf-8", errors="surrogatepass")
    else:
        digest_input = payload
    sha = hashlib.sha256(digest_input).hexdigest()
    job_id = f"{sha[:16]}-{domain}"

    experts = registry.for_modality(modality)
    if not experts:
        return build_report(
            job_id=job_id,
            content_sha256=sha,
            modality=modality,
            domain=domain,
            evidence=[],
            e_value=None,
            abstain_reasons=[AbstainReason.UNSUPPORTED_MODALITY],
            versions=versions,
            alpha_triage=settings.alpha_triage,
            alpha_decision=settings.alpha_decision,
            limitations=out_limitations,
        )

    ledger = EvidenceLedger()
    items: list[EvidenceItem] = []
    for expert in experts:
        versions[expert.expert_id] = expert.version
        item = _run_expert(
            expert,
            payload,
            modality=modality,
            domain=domain,
            store=store,
            policy=policy,
            versions=versions,
            limitations=out_limitations,
        )
        items.append(item)
        # Experts looking at the same item are dependent: the ledger combines them by mean.
        ledger.add_item(sha, item)

    reasons: list[AbstainReason] = []
    for item in items:
        if item.abstained is not None and item.abstained not in reasons:
            reasons.append(item.abstained)
    return build_report(
        job_id=job_id,
        content_sha256=sha,
        modality=modality,
        domain=domain,
        evidence=items,
        e_value=ledger.unit_e_value(sha),
        abstain_reasons=reasons,
        versions=versions,
        alpha_triage=settings.alpha_triage,
        alpha_decision=settings.alpha_decision,
        limitations=out_limitations,
    )
