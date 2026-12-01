"""Gateway configuration, read from ``AGD_*`` environment variables."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, Field, model_validator

T = TypeVar("T")


def _parse(env: Mapping[str, str], name: str, cast: Callable[[str], T]) -> T | None:
    """Parse an optional env var; an unset or blank variable yields None (use the default)."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return cast(raw.strip())
    except ValueError as exc:
        raise ValueError(f"invalid value for {name}: {raw!r} ({cast.__name__} expected)") from exc


class Settings(BaseModel):
    max_upload_bytes: int = Field(default=25 * 2**20, ge=0)
    cors_origins: list[str] = Field(default_factory=list)
    calibration_dir: Path = Path("calibrations")
    alpha_triage: float = 1e-2
    alpha_decision: float = 1e-4

    @model_validator(mode="after")
    def _alphas_consistent(self) -> Settings:
        if not (0.0 < self.alpha_decision <= self.alpha_triage < 1.0):
            raise ValueError("alphas must satisfy 0 < alpha_decision <= alpha_triage < 1")
        return self

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``AGD_*`` variables; raise ValueError naming a bad variable."""
        env = os.environ if env is None else env
        values: dict[str, object] = {}
        for field, name, cast in (
            ("max_upload_bytes", "AGD_MAX_UPLOAD_BYTES", int),
            ("alpha_triage", "AGD_ALPHA_TRIAGE", float),
            ("alpha_decision", "AGD_ALPHA_DECISION", float),
        ):
            parsed = _parse(env, name, cast)
            if parsed is not None:
                values[field] = parsed
        origins = env.get("AGD_CORS_ORIGINS", "")
        values["cors_origins"] = [o.strip() for o in origins.split(",") if o.strip()]
        calibration_dir = env.get("AGD_CALIBRATION_DIR", "").strip()
        if calibration_dir:
            values["calibration_dir"] = Path(calibration_dir)
        try:
            return cls(**values)
        except ValueError as exc:
            raise ValueError(f"invalid AGD_* configuration: {exc}") from exc
