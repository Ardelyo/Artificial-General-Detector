import random

import pytest
from fastapi.testclient import TestClient

from agd.core.calibration import HumanNullCalibrator
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.gateway.app import create_app, exceeds_declared_length
from agd.gateway.settings import Settings

LONG = " ".join(f"word{i % 97} appears here in sentence {i}." for i in range(60))


def calibrated_dir(tmp_path):
    rng = random.Random(0); ex = HeuristicTextExpert()
    scores = [ex.analyze(" ".join(f"w{rng.randint(0, 400)}" for _ in range(200))).raw_score
              for _ in range(250)]
    HumanNullCalibrator.fit(scores, expert_id="heuristic-text", expert_version="0.1.0",
        domain="text:en:general", corpus_id="unit-human", frozen_at="2026-12-01",
        item_sha256={f"{i:064x}" for i in range(250)}).save(
        tmp_path / "heuristic-text__text-en-general.json")
    return tmp_path

def client(tmp_path, **kw):
    return TestClient(create_app(Settings(calibration_dir=tmp_path, **kw)))

def test_deterministic_no_random(tmp_path):
    c = client(calibrated_dir(tmp_path))
    a = c.post("/v1/analyze/text", json={"text": LONG}).json()
    b = c.post("/v1/analyze/text", json={"text": LONG}).json()
    assert a == b and a["schema_version"] == "agd.report/1" and a["band"] != "ABSTAINED"
    assert "human" not in a["band"].lower()

def test_uncalibrated_domain_abstains(tmp_path):
    r = client(calibrated_dir(tmp_path)).post(
        "/v1/analyze/text", json={"text": LONG, "domain": "text:id:formal"}).json()
    assert r["band"] == "ABSTAINED" and r["abstain_reasons"] == ["uncalibrated_domain"]

def test_empty_text_abstains_not_500(tmp_path):
    r = client(calibrated_dir(tmp_path)).post("/v1/analyze/text", json={"text": "  \u200b "})
    assert r.status_code == 200 and r.json()["abstain_reasons"] == ["too_short"]

def test_upload_limits_and_type_routing(tmp_path):
    c = client(calibrated_dir(tmp_path), max_upload_bytes=1000)
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 992  # exactly 1000 bytes, mislabelled as audio
    ok = c.post("/v1/analyze/file", files={"file": ("a.wav", png, "audio/wav")})
    assert ok.status_code == 200 and ok.json()["modality"] == "image"
    assert ok.json()["abstain_reasons"] == ["unsupported_modality"]
    big = c.post("/v1/analyze/file", files={"file": ("a.png", png + b"0", "image/png")})
    assert big.status_code == 413
    assert c.post("/v1/analyze/file", files={"file": ("x.bin", b"hello", "image/png")}).status_code == 415
    assert c.post("/v1/analyze/file", files={"file": ("e.png", b"", "image/png")}).status_code == 415

def test_health_degraded_on_tampered_calibration(tmp_path):
    d = calibrated_dir(tmp_path); (d / "bad__x.json").write_text("{")
    h = client(d).get("/v1/health").json()
    assert h["status"] == "degraded" and h["rejected_calibrations"] == ["bad__x.json"]
    assert h["calibrations"] == 1

def test_core_main_has_no_random():
    with open("core/main.py", encoding="utf-8") as fh:
        src = fh.read()
    assert "random" not in src and "create_app" in src


# ---- extras required by rulings ----

def test_health_ok_and_experts(tmp_path):
    c = client(calibrated_dir(tmp_path))
    h = c.get("/v1/health").json()
    assert h == {"status": "ok", "experts": 1, "calibrations": 1, "rejected_calibrations": []}
    info = c.get("/v1/experts").json()
    assert info[0]["expert_id"] == "heuristic-text" and info[0]["status"] == "experimental"

def test_health_degraded_without_calibrations(tmp_path):
    h = client(tmp_path).get("/v1/health").json()
    assert h["status"] == "degraded" and h["calibrations"] == 0

def test_text_over_limit_is_413(tmp_path):
    c = client(calibrated_dir(tmp_path), max_upload_bytes=100)
    assert c.post("/v1/analyze/text", json={"text": "a" * 100}).status_code == 200
    assert c.post("/v1/analyze/text", json={"text": "a" * 101}).status_code == 413
    # limit is on UTF-8 bytes, not characters: 51 two-byte characters = 102 bytes
    assert c.post("/v1/analyze/text", json={"text": "é" * 51}).status_code == 413
    assert c.post("/v1/analyze/text", json={"text": "é" * 50}).status_code == 200

@pytest.mark.parametrize("header,expected", [
    (None, False), ("abc", False), ("-1", False), ("1_000", False), ("", False),
    (str(1000 + 65536), False), (str(1000 + 65537), True),
])
def test_exceeds_declared_length(header, expected):
    assert exceeds_declared_length(header, 1000) is expected

def test_oversized_declared_content_length_rejected_before_read(tmp_path):
    c = client(calibrated_dir(tmp_path), max_upload_bytes=1000)
    r = c.post("/v1/analyze/file", files={"file": ("a.png", b"\x89PNG\r\n\x1a\n", "image/png")},
               headers={"Content-Length": str(1000 + 65537)})
    assert r.status_code == 413

@pytest.mark.parametrize("domain", ["../etc/passwd", "", "a b", "x" * 65, "text:en\n"])
def test_text_domain_validated(tmp_path, domain):
    r = client(calibrated_dir(tmp_path)).post(
        "/v1/analyze/text", json={"text": LONG, "domain": domain})
    assert r.status_code == 422

@pytest.mark.parametrize("domain", ["../etc/passwd", "", "text:en\n"])
def test_file_domain_validated(tmp_path, domain):
    r = client(calibrated_dir(tmp_path)).post(
        "/v1/analyze/file", data={"domain": domain},
        files={"file": ("a.png", b"\x89PNG\r\n\x1a\n" + b"0" * 20, "image/png")})
    assert r.status_code == 422

def test_file_default_domain_follows_sniffed_modality(tmp_path):
    r = client(calibrated_dir(tmp_path)).post(
        "/v1/analyze/file", files={"file": ("a", b"OggS" + b"0" * 20, "image/png")})
    assert r.status_code == 200 and r.json()["domain"] == "audio:en:general"

def test_no_cors_by_default(tmp_path):
    r = client(calibrated_dir(tmp_path)).get(
        "/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers

def test_cors_allowlist_without_credentials(tmp_path):
    c = client(calibrated_dir(tmp_path), cors_origins=["https://ok.example"])
    r = c.get("/v1/health", headers={"Origin": "https://ok.example"})
    assert r.headers["access-control-allow-origin"] == "https://ok.example"
    assert "access-control-allow-credentials" not in r.headers
    r2 = c.get("/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r2.headers


# ---- fix round 1 ----

import asyncio
import json

from agd.gateway.app import BodyLimitMiddleware


def test_lone_surrogate_text_is_422_not_500(tmp_path):
    c = client(calibrated_dir(tmp_path))
    r = c.post("/v1/analyze/text", content='{"text": "hello \\ud800 world"}',
               headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_text_body_over_limit_is_413_before_parsing(tmp_path):
    c = client(calibrated_dir(tmp_path), max_upload_bytes=100)
    body = json.dumps({"text": "a" * (100 + 65536)})  # body strictly larger than max + 65536
    r = c.post("/v1/analyze/text", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json() == {"detail": "payload too large"}


def _multipart(payload: bytes, boundary: str = "BOUNDARY") -> bytes:
    return (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").encode() \
        + payload + f"\r\n--{boundary}--\r\n".encode()


def test_chunked_upload_without_content_length_is_413_and_never_reaches_handler(
        tmp_path, monkeypatch):
    calls = []

    async def spy(upload, max_bytes, *a, **kw):
        calls.append(1)
        raise AssertionError("handler must not be reached")

    monkeypatch.setattr("agd.gateway.app.read_limited", spy)
    c = client(calibrated_dir(tmp_path), max_upload_bytes=1000)
    body = _multipart(b"\x89PNG\r\n\x1a\n" + b"0" * (1000 + 65536 + 10))

    def gen():
        for i in range(0, len(body), 4096):
            yield body[i:i + 4096]

    r = c.post("/v1/analyze/file", content=gen(),
               headers={"Content-Type": "multipart/form-data; boundary=BOUNDARY"})
    assert r.status_code == 413 and calls == []


def test_at_limit_upload_still_ok_through_body_limit(tmp_path):
    c = client(calibrated_dir(tmp_path), max_upload_bytes=1000)
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 992
    assert c.post("/v1/analyze/file", files={"file": ("a.png", png, "image/png")}).status_code == 200


def test_body_limit_middleware_bounds_bytes_passed_downstream():
    seen = []
    sent = []

    async def downstream(scope, receive, send):
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                break
            seen.append(len(msg["body"]))
            if not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"late"})

    fed = []

    async def receive():
        fed.append(1)
        return {"type": "http.request", "body": b"x" * 1000, "more_body": True}

    async def send(msg):
        sent.append(msg)

    mw = BodyLimitMiddleware(downstream, max_upload_bytes=1000)
    scope = {"type": "http", "method": "POST", "path": "/v1/analyze/file", "headers": []}
    asyncio.run(mw(scope, receive, send))
    assert sent[0]["status"] == 413
    assert sum(seen) <= 1000 + 65536
    assert len(fed) < 100  # stopped reading instead of draining an endless stream
    assert not any(m.get("body") == b"late" for m in sent)  # downstream reply suppressed


def test_tampered_domain_calibration_makes_domain_uncalibrated(tmp_path):
    d = calibrated_dir(tmp_path)
    f = d / "heuristic-text__text-en-general.json"
    doc = json.loads(f.read_text())
    doc["scores"][0] += 0.001  # content_sha256 deliberately NOT recomputed
    f.write_text(json.dumps(doc))
    c = client(d)
    h = c.get("/v1/health").json()
    assert h["status"] == "degraded" and h["calibrations"] == 0
    assert h["rejected_calibrations"] == ["heuristic-text__text-en-general.json"]
    r = c.post("/v1/analyze/text", json={"text": LONG, "domain": "text:en:general"}).json()
    assert r["band"] == "ABSTAINED" and r["abstain_reasons"] == ["uncalibrated_domain"]



# ---- final review: default domain is flagged ----

DEFAULTED = "domain defaulted to text:en:general"


def test_text_without_domain_is_flagged_as_defaulted(tmp_path):
    c = client(calibrated_dir(tmp_path))
    r = c.post("/v1/analyze/text", json={"text": LONG}).json()
    assert r["domain"] == "text:en:general" and DEFAULTED in r["limitations"]
    r = c.post("/v1/analyze/text", json={"text": LONG, "domain": None}).json()
    assert r["domain"] == "text:en:general" and DEFAULTED in r["limitations"]
    r = c.post("/v1/analyze/text", json={"text": LONG, "domain": "text:en:general"}).json()
    assert DEFAULTED not in r["limitations"]


def test_file_without_domain_is_flagged_as_defaulted(tmp_path):
    c = client(calibrated_dir(tmp_path))
    r = c.post("/v1/analyze/file", files={"file": ("a", b"OggS" + b"0" * 20, "audio/ogg")}).json()
    assert "domain defaulted to audio:en:general" in r["limitations"]
    r = c.post("/v1/analyze/file", data={"domain": "audio:en:general"},
               files={"file": ("a", b"OggS" + b"0" * 20, "audio/ogg")}).json()
    assert not any(lim.startswith("domain defaulted") for lim in r["limitations"])
