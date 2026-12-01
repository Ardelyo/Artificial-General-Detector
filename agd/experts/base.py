"""Expert contract: the interface every AGD detection expert implements."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from agd.core.evidence import ExpertOutput, Modality


@runtime_checkable
class Expert(Protocol):
    """A detector for one modality that turns a payload into raw evidence."""

    expert_id: str
    version: str
    modality: Modality
    status: Literal["experimental", "validated"]

    def analyze(self, payload: bytes | str) -> ExpertOutput: ...
