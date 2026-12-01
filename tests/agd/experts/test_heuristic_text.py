import math

import pytest

from agd.core.evidence import Modality
from agd.experts.base import Expert
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.text_normalize import NORMALIZATION_VERSION, normalize_text

TXT = (
    "The committee reviewed the proposal carefully. It found several gaps in the budget. "
    "Members asked for revised numbers by Friday. Nobody expected the delay to last a month."
) * 3


def test_deterministic_and_bounded():
    ex = HeuristicTextExpert()
    a, b = ex.analyze(TXT), ex.analyze(TXT)
    assert a == b and 0.0 <= a.raw_score <= 1.0 and a.n_units == len(TXT.split())


def test_normalization_invariance():
    dirty = TXT.replace("The", "Ｔｈｅ").replace(" ", " \u200b", 5)
    ex = HeuristicTextExpert()
    assert normalize_text(dirty) == normalize_text(TXT)
    assert ex.analyze(dirty).raw_score == ex.analyze(TXT).raw_score


def test_empty_text_has_zero_units():
    assert HeuristicTextExpert().analyze("   \u200b ").n_units == 0


def test_empty_text_all_zero_output():
    out = HeuristicTextExpert().analyze("   \u200b ")
    assert out.raw_score == 0.0
    assert out.n_units == 0
    assert out.embedding == [0.0, 0.0, 0.0, 0.0]
    assert out.features and all(v == 0.0 for v in out.features.values())
    assert len(out.features) == 4


def test_metadata_and_protocol():
    ex = HeuristicTextExpert()
    assert ex.expert_id == "heuristic-text"
    assert ex.version == "0.1.0"
    assert ex.modality is Modality.TEXT
    assert ex.status == "experimental"
    assert isinstance(ex, Expert)
    out = ex.analyze(TXT)
    assert out.expert_id == ex.expert_id
    assert out.expert_version == ex.version
    assert out.embedding is not None and len(out.embedding) == 4


def test_normalize_text_rules():
    assert NORMALIZATION_VERSION == "nfkc-zw/1"
    assert normalize_text("a\u200bb\u200c\u200d\u2060\ufeffc") == "abc"
    assert normalize_text("  a \t\n  b  ") == "a b"
    assert normalize_text("Ｔｈｅ") == "The"


def test_bytes_payload_equals_str_payload():
    ex = HeuristicTextExpert()
    assert ex.analyze(TXT.encode("utf-8")) == ex.analyze(TXT)


def test_invalid_utf8_bytes_do_not_raise():
    out = HeuristicTextExpert().analyze(b"hello \xff\xfe world \x80 again and again more words")
    assert 0.0 <= out.raw_score <= 1.0


@pytest.mark.parametrize(
    "text",
    [
        "word",
        "!!! ... ??? ,,, ;;;",
        "word " * 10_000,
        "😀 😀 😀 🎉 🎉 🚀",
        "lorem ipsum dolor sit amet " * 4000 + "end",
        "a" * 100_000,
        ".",
        "a. b. c.",
        "",
    ],
)
def test_bounded_for_adversarial_input(text):
    out = HeuristicTextExpert().analyze(text)
    assert math.isfinite(out.raw_score)
    assert 0.0 <= out.raw_score <= 1.0
    assert all(math.isfinite(v) for v in out.features.values())
    assert out.embedding is not None and all(math.isfinite(v) for v in out.embedding)
    assert out.n_units >= 0
