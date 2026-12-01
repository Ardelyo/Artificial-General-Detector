"""Leakage-guarded calibration and evaluation of experts.

Calibration uses human items only. Evaluation refuses any item whose sha256 appears in the
calibration set, never skips mismatched items silently, and never tunes anything on test data.
"""

from __future__ import annotations

import logging

from agd.core.abstention import AbstentionPolicy
from agd.core.calibration import MIN_CALIBRATION_SIZE, CalibrationError, HumanNullCalibrator
from agd.core.evalue import p_to_e, reject
from agd.core.report import ELEVATED_THRESHOLD
from agd.eval.manifest import ManifestError, ManifestItem
from agd.eval.metrics import auroc, bootstrap_ci, clopper_pearson_upper, tpr_at_fpr
from agd.experts.base import Expert

logger = logging.getLogger(__name__)


class LeakageError(Exception):
    """Test items overlap the calibration corpus."""


def calibrate_expert(
    expert: Expert,
    items: list[ManifestItem],
    *,
    domain: str,
    corpus_id: str,
    frozen_at: str,
    policy: AbstentionPolicy | None = None,
) -> HumanNullCalibrator:
    """Fit a human-null calibration on the human items of `domain`.

    Items the gateway would abstain on as too short (fewer units than the abstention policy's
    minimum for the expert's modality) are dropped, and that minimum is recorded in the
    calibration as `min_units`, so calibration and served items pass the same filter.
    """
    policy = policy if policy is not None else AbstentionPolicy()
    ai = [i.id for i in items if i.label == "ai"]
    if ai:
        raise ManifestError(
            f"calibration manifest must be human-only; found {len(ai)} AI item(s), e.g. {ai[0]!r}"
        )
    human = [i for i in items if i.label == "human" and i.domain == domain]
    if len(human) < MIN_CALIBRATION_SIZE:
        raise ManifestError(
            f"need at least {MIN_CALIBRATION_SIZE} human items in domain {domain!r}, "
            f"got {len(human)}"
        )
    min_units = policy.min_units_for(expert.modality)
    analyzed = [(i, expert.analyze(i.payload())) for i in human]
    kept = [(i, o) for i, o in analyzed if o.n_units >= min_units]
    n_dropped = len(analyzed) - len(kept)
    if n_dropped:
        logger.info(
            "dropped %d of %d human item(s) with fewer than min_units=%d units",
            n_dropped,
            len(analyzed),
            min_units,
        )
    if len(kept) < MIN_CALIBRATION_SIZE:
        raise ManifestError(
            f"need at least {MIN_CALIBRATION_SIZE} human items in domain {domain!r} with at "
            f"least min_units={min_units} units; got {len(kept)} ({n_dropped} dropped as too short)"
        )
    human = [i for i, _ in kept]
    outputs = [o for _, o in kept]
    embeddings = (
        [o.embedding for o in outputs] if all(o.embedding is not None for o in outputs) else None
    )
    return HumanNullCalibrator.fit(
        [o.raw_score for o in outputs],
        expert_id=expert.expert_id,
        expert_version=expert.version,
        domain=domain,
        corpus_id=corpus_id,
        frozen_at=frozen_at,
        item_sha256=[i.sha256 for i in human],
        embeddings=embeddings,
        min_units=min_units,
    )


def evaluate_expert(
    expert: Expert,
    items: list[ManifestItem],
    calibrator: HumanNullCalibrator,
    alpha_triage: float = 1e-2,
    policy: AbstentionPolicy | None = None,
) -> dict:
    """Evaluate an expert on labelled items the gateway would actually score.

    Items below max(policy minimum, calibrator.min_units) units are dropped (the gateway
    abstains on them) and counted in `n_dropped_below_min_units`. With n calibration scores the
    largest attainable single-item e-value is e(1/(n+1)); `ai_evidence_reachable` is False when
    it is below 1/alpha_triage, in which case `human_flag_rate_at_alpha_triage` is 0 by
    construction and says nothing about validity.
    """
    policy = policy if policy is not None else AbstentionPolicy()
    leaked = sorted({i.sha256 for i in items} & calibrator.item_sha256)
    if leaked:
        raise LeakageError(
            f"{len(leaked)} test item(s) also appear in the calibration corpus "
            f"{calibrator.corpus_id!r} (leakage), e.g. sha256 {leaked[0]}"
        )
    if (expert.expert_id, expert.version) != (calibrator.expert_id, calibrator.expert_version):
        raise CalibrationError(
            f"calibration is for {calibrator.expert_id}@{calibrator.expert_version}, "
            f"not {expert.expert_id}@{expert.version}"
        )
    wrong = [i.id for i in items if i.domain != calibrator.domain]
    if wrong:
        raise ValueError(
            f"{len(wrong)} item(s) not in calibration domain {calibrator.domain!r}, "
            f"e.g. {wrong[0]!r}"
        )
    min_units = max(policy.min_units_for(expert.modality), calibrator.min_units)
    analyzed = [(i, expert.analyze(i.payload())) for i in items]
    kept = [(i, o) for i, o in analyzed if o.n_units >= min_units]
    n_dropped = len(analyzed) - len(kept)
    items = [i for i, _ in kept]
    labels = [1 if i.label == "ai" else 0 for i in items]
    n_ai = sum(labels)
    n_human = len(labels) - n_ai
    if n_ai == 0 or n_human == 0:
        raise ManifestError(
            f"evaluation needs both classes; got {n_human} human and {n_ai} ai item(s)"
            f" after dropping {n_dropped} item(s) below min_units={min_units}"
        )

    scores = [float(o.raw_score) for _, o in kept]
    flags = elevated = 0
    for lab, score in zip(labels, scores, strict=True):
        if lab == 0:
            _, e = calibrator.evaluate(score, "marginal")
            flags += reject(e, alpha_triage)
            elevated += e >= ELEVATED_THRESHOLD
    n_calibration = len(calibrator.scores)
    max_e = p_to_e(1.0 / (n_calibration + 1))

    def tpr01(lab, sc):
        return tpr_at_fpr(lab, sc, 0.01)

    auroc_lo, auroc_hi = bootstrap_ci(auroc, labels, scores)
    tpr_lo, tpr_hi = bootstrap_ci(tpr01, labels, scores)
    return {
        "n": len(items),
        "n_human": n_human,
        "n_ai": n_ai,
        "auroc": float(auroc(labels, scores)),
        "auroc_ci": [auroc_lo, auroc_hi],
        "tpr_at_1pct_fpr": float(tpr_at_fpr(labels, scores, 0.01)),
        "tpr_at_1pct_fpr_ci": [tpr_lo, tpr_hi],
        "tpr_at_0_1pct_fpr": float(tpr_at_fpr(labels, scores, 0.001)),
        "human_flag_rate_at_alpha_triage": flags / n_human,
        "human_flag_rate_at_alpha_triage_ci_upper": clopper_pearson_upper(flags, n_human),
        "human_elevated_rate": elevated / n_human,
        "n_calibration": n_calibration,
        "max_attainable_e": max_e,
        "ai_evidence_reachable": bool(reject(max_e, alpha_triage)),
        "n_dropped_below_min_units": n_dropped,
        "min_units": min_units,
        "expert_id": calibrator.expert_id,
        "expert_version": calibrator.expert_version,
        "calibration_corpus": calibrator.corpus_id,
    }
