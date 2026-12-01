import math

import pytest
from pydantic import ValidationError

from agd.core.evidence import Band, ExpertOutput, Modality, Report, Segment


def test_expert_output_rejects_non_finite():
    with pytest.raises(ValidationError):
        ExpertOutput(expert_id="x", expert_version="1", raw_score=math.nan, n_units=1)


def test_segment_requires_start_before_end():
    with pytest.raises(ValidationError):
        Segment(start=5, end=5, unit="word")


def test_report_roundtrip_and_schema():
    r = Report(job_id="j", content_sha256="0"*64, modality=Modality.TEXT, domain="text:en:general",
               band=Band.NO_EVIDENCE, e_value=0.5, alpha_triage=1e-2, alpha_decision=1e-4,
               evidence=[], abstain_reasons=[], limitations=[], disclaimer="d", versions={})
    again = Report.model_validate_json(r.model_dump_json())
    assert again == r and again.schema_version == "agd.report/1" and again.authenticity == "ABSENT"


def test_band_has_no_human_member():
    assert not any("HUMAN" in b.value for b in Band)
