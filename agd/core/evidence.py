"""Evidence data contracts shared by every AGD component."""

from __future__ import annotations

import math
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"
    UNKNOWN = "unknown"


class Segment(BaseModel):
    start: float
    end: float
    unit: Literal["char", "word", "sentence", "second", "frame"]
    score: float | None = None

    @model_validator(mode="after")
    def _start_before_end(self) -> Segment:
        if not self.start < self.end:
            raise ValueError("segment start must be strictly less than end")
        return self


class ExpertOutput(BaseModel):
    expert_id: str
    expert_version: str
    raw_score: float
    n_units: int = Field(ge=0)
    segments: list[Segment] = Field(default_factory=list)
    embedding: list[float] | None = None
    features: dict[str, float] = Field(default_factory=dict)

    @field_validator("raw_score")
    @classmethod
    def _raw_score_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("raw_score must be finite")
        return v


class AbstainReason(str, Enum):
    TOO_SHORT = "too_short"
    UNCALIBRATED_DOMAIN = "uncalibrated_domain"
    OUT_OF_DISTRIBUTION = "out_of_distribution"
    EXPERT_ERROR = "expert_error"
    UNSUPPORTED_MODALITY = "unsupported_modality"


class EvidenceItem(BaseModel):
    expert_id: str
    expert_version: str
    domain: str
    raw_score: float | None
    p_value: float | None
    e_value: float | None
    abstained: AbstainReason | None
    features: dict[str, float] = Field(default_factory=dict)
    segments: list[Segment] = Field(default_factory=list)
    # How p_value was computed. "marginal" conformal p-values (and their e-values) are valid
    # only marginally over the calibration draw, so the ledger never multiplies them; only
    # calibration-conditional e-values may be multiplied (spec 5.3). None = not declared, the
    # caller is responsible for the independence claim.
    p_mode: Literal["marginal", "conditional"] | None = None


class Band(str, Enum):
    STRONG_AI_EVIDENCE = "STRONG_AI_EVIDENCE"
    AI_EVIDENCE = "AI_EVIDENCE"
    ELEVATED = "ELEVATED"
    NO_EVIDENCE = "NO_EVIDENCE"
    ABSTAINED = "ABSTAINED"


class Report(BaseModel):
    schema_version: Literal["agd.report/1"] = "agd.report/1"
    job_id: str
    content_sha256: str
    modality: Modality
    domain: str
    band: Band
    e_value: float | None
    alpha_triage: float
    alpha_decision: float
    evidence: list[EvidenceItem]
    abstain_reasons: list[AbstainReason]
    authenticity: Literal["VERIFIED", "INVALID", "ABSENT"] = "ABSENT"
    limitations: list[str]
    disclaimer: str
    versions: dict[str, str]
