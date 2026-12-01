import pytest

from agd.core.evidence import Modality
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.registry import ExpertRegistry


def test_registry():
    reg = ExpertRegistry()
    reg.register(HeuristicTextExpert())
    assert [e.expert_id for e in reg.for_modality(Modality.TEXT)] == ["heuristic-text"]
    assert reg.for_modality(Modality.IMAGE) == []
    assert reg.info()[0]["status"] == "experimental"
    with pytest.raises(ValueError):
        reg.register(HeuristicTextExpert())


def test_info_keys_and_modality_value():
    reg = ExpertRegistry()
    reg.register(HeuristicTextExpert())
    assert reg.info() == [
        {
            "expert_id": "heuristic-text",
            "version": "0.1.0",
            "modality": "text",
            "status": "experimental",
        }
    ]


def test_get_known_and_unknown():
    reg = ExpertRegistry()
    ex = HeuristicTextExpert()
    reg.register(ex)
    assert reg.get("heuristic-text") is ex
    with pytest.raises(KeyError, match="nope"):
        reg.get("nope")


class _Other:
    expert_id = "other-text"
    version = "1"
    modality = Modality.TEXT
    status = "validated"

    def analyze(self, payload):  # pragma: no cover - not called
        raise NotImplementedError


def test_for_modality_preserves_registration_order():
    reg = ExpertRegistry()
    reg.register(_Other())
    reg.register(HeuristicTextExpert())
    assert [e.expert_id for e in reg.for_modality(Modality.TEXT)] == [
        "other-text",
        "heuristic-text",
    ]
    assert [d["expert_id"] for d in reg.info()] == ["other-text", "heuristic-text"]
