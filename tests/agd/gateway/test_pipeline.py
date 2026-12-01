import hashlib
import logging
import random

import pytest

from agd.core.calibration import CalibrationStore, HumanNullCalibrator
from agd.core.evidence import AbstainReason, Modality
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.registry import ExpertRegistry
from agd.experts.text_normalize import NORMALIZATION_VERSION, normalize_text
from agd.gateway.pipeline import analyze_payload
from agd.gateway.settings import Settings


class Boom:
    expert_id, version, modality, status = "boom", "0", Modality.TEXT, "experimental"
    def analyze(self, payload): raise RuntimeError("model failed")

def test_expert_error_is_contained(tmp_path):
    reg = ExpertRegistry(); reg.register(Boom())
    r = analyze_payload("text " * 200, modality=Modality.TEXT, domain="text:en:general",
                        registry=reg, store=CalibrationStore(tmp_path), settings=Settings())
    assert r.band.value == "ABSTAINED" and r.evidence[0].abstained.value == "expert_error"


class Secret:
    expert_id, version, modality, status = "secret", "1", Modality.TEXT, "experimental"
    def analyze(self, payload): raise RuntimeError("S3CRET-/etc/passwd-detail")

def test_expert_exception_text_not_in_report_but_logged(tmp_path, caplog):
    reg = ExpertRegistry(); reg.register(Secret())
    with caplog.at_level(logging.WARNING):
        r = analyze_payload("text " * 200, modality=Modality.TEXT, domain="text:en:general",
                            registry=reg, store=CalibrationStore(tmp_path), settings=Settings())
    assert "S3CRET" not in r.model_dump_json()
    item = r.evidence[0]
    assert item.raw_score is None and item.p_value is None and item.e_value is None
    assert r.abstain_reasons == [AbstainReason.EXPERT_ERROR]
    assert any(rec.levelno == logging.WARNING and "secret" in rec.getMessage()
               for rec in caplog.records)


def make_store(tmp_path):
    rng = random.Random(0); ex = HeuristicTextExpert()
    scores = [ex.analyze(" ".join(f"w{rng.randint(0, 400)}" for _ in range(200))).raw_score
              for _ in range(250)]
    HumanNullCalibrator.fit(scores, expert_id="heuristic-text", expert_version="0.1.0",
        domain="text:en:general", corpus_id="unit-human", frozen_at="2026-12-01",
        item_sha256={f"{i:064x}" for i in range(250)}).save(
        tmp_path / "heuristic-text__text-en-general.json")
    store = CalibrationStore(tmp_path)
    assert store.load_all() == []
    return store

def registry():
    reg = ExpertRegistry(); reg.register(HeuristicTextExpert()); return reg

TEXT = " ".join(f"word{i % 97} appears here in sentence {i}." for i in range(60))

def test_calibrated_text_report_fields(tmp_path):
    r = analyze_payload(TEXT, modality=Modality.TEXT, domain="text:en:general",
                        registry=registry(), store=make_store(tmp_path), settings=Settings())
    sha = hashlib.sha256(normalize_text(TEXT).encode("utf-8")).hexdigest()
    assert r.content_sha256 == sha and r.job_id == sha[:16] + "-text:en:general"
    assert r.e_value is not None and r.abstain_reasons == []
    assert r.evidence[0].p_value is not None and r.evidence[0].e_value == r.e_value
    assert r.versions == {
        "heuristic-text": "0.1.0",
        "normalization": NORMALIZATION_VERSION,
        "calibration:heuristic-text:text:en:general": "unit-human",
    }

def test_text_hash_is_of_normalized_text(tmp_path):
    kw = {"modality": Modality.TEXT, "domain": "text:en:general", "registry": registry(),
          "store": make_store(tmp_path), "settings": Settings()}
    a = analyze_payload(TEXT, **kw)
    b = analyze_payload("\u200b" + TEXT.replace(" ", "  ") + " ", **kw)
    assert a.content_sha256 == b.content_sha256

def test_alphas_come_from_settings(tmp_path):
    r = analyze_payload(TEXT, modality=Modality.TEXT, domain="text:en:general",
                        registry=registry(), store=make_store(tmp_path),
                        settings=Settings(alpha_triage=0.05, alpha_decision=0.001))
    assert (r.alpha_triage, r.alpha_decision) == (0.05, 0.001)

def test_modality_without_experts_abstains_unsupported(tmp_path):
    payload = b"\x89PNG\r\n\x1a\n" + b"0" * 10
    r = analyze_payload(payload, modality=Modality.IMAGE, domain="image:en:general",
                        registry=registry(), store=CalibrationStore(tmp_path),
                        settings=Settings())
    assert r.band.value == "ABSTAINED" and r.evidence == [] and r.e_value is None
    assert r.abstain_reasons == [AbstainReason.UNSUPPORTED_MODALITY]
    assert r.content_sha256 == hashlib.sha256(payload).hexdigest()

def test_distinct_abstain_reasons_first_seen_order(tmp_path):
    reg = ExpertRegistry(); reg.register(Boom()); reg.register(HeuristicTextExpert())
    r = analyze_payload("short", modality=Modality.TEXT, domain="text:en:general",
                        registry=reg, store=make_store(tmp_path), settings=Settings())
    assert r.abstain_reasons == [AbstainReason.EXPERT_ERROR, AbstainReason.TOO_SHORT]

def test_one_expert_error_does_not_hide_other_evidence(tmp_path):
    reg = ExpertRegistry(); reg.register(Boom()); reg.register(HeuristicTextExpert())
    r = analyze_payload(TEXT, modality=Modality.TEXT, domain="text:en:general",
                        registry=reg, store=make_store(tmp_path), settings=Settings())
    assert r.e_value is not None and r.band.value != "ABSTAINED"
    assert r.evidence[0].abstained == AbstainReason.EXPERT_ERROR


def test_settings_defaults_and_env():
    s = Settings.from_env({})
    assert s.max_upload_bytes == 25 * 2**20 and s.cors_origins == []
    assert (s.alpha_triage, s.alpha_decision) == (1e-2, 1e-4)
    s = Settings.from_env({"AGD_MAX_UPLOAD_BYTES": "5", "AGD_CORS_ORIGINS": "http://a, http://b,",
                           "AGD_CALIBRATION_DIR": "/x", "AGD_ALPHA_TRIAGE": "0.05",
                           "AGD_ALPHA_DECISION": "0.001"})
    assert s.max_upload_bytes == 5 and s.cors_origins == ["http://a", "http://b"]
    assert str(s.calibration_dir) == "/x" and s.alpha_triage == 0.05

@pytest.mark.parametrize("var,val", [
    ("AGD_MAX_UPLOAD_BYTES", "lots"), ("AGD_ALPHA_TRIAGE", "x"), ("AGD_ALPHA_DECISION", "1e-"),
])
def test_settings_bad_numeric_names_variable(var, val):
    with pytest.raises(ValueError, match=var):
        Settings.from_env({var: val})

def test_settings_rejects_inconsistent_alphas():
    with pytest.raises(ValueError):
        Settings(alpha_triage=1e-4, alpha_decision=1e-2)


def test_analyze_payload_never_raises_on_lone_surrogate(tmp_path):
    r = analyze_payload("hello \ud800 world " * 50, modality=Modality.TEXT,
                        domain="text:en:general", registry=registry(),
                        store=make_store(tmp_path), settings=Settings())
    assert len(r.content_sha256) == 64
