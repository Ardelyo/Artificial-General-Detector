"""Registry of available experts, keyed by ``expert_id``."""

from __future__ import annotations

from agd.core.evidence import Modality
from agd.experts.base import Expert


class ExpertRegistry:
    def __init__(self) -> None:
        self._experts: dict[str, Expert] = {}

    def register(self, expert: Expert) -> None:
        if expert.expert_id in self._experts:
            raise ValueError(f"expert already registered: {expert.expert_id!r}")
        self._experts[expert.expert_id] = expert

    def get(self, expert_id: str) -> Expert:
        try:
            return self._experts[expert_id]
        except KeyError:
            known = ", ".join(sorted(self._experts)) or "none"
            raise KeyError(f"unknown expert_id {expert_id!r} (registered: {known})") from None

    def for_modality(self, m: Modality) -> list[Expert]:
        return [e for e in self._experts.values() if e.modality == m]

    def info(self) -> list[dict]:
        return [
            {
                "expert_id": e.expert_id,
                "version": e.version,
                "modality": e.modality.value,
                "status": e.status,
            }
            for e in self._experts.values()
        ]
