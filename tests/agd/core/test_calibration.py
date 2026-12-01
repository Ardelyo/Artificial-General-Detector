import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from agd.core.calibration import (
    CalibrationError,
    CalibrationStore,
    HumanNullCalibrator,
    calibration_filename,
)


def make(n=300, **overrides):
    scores = [i / n for i in range(n)]
    kwargs = {
        "expert_id": "heuristic-text",
        "expert_version": "0.1.0",
        "domain": "text:en:general",
        "corpus_id": "unit",
        "frozen_at": "2026-12-01",
        "item_sha256": {f"{i:064x}" for i in range(n)},
    }
    kwargs.update(overrides)
    return HumanNullCalibrator.fit(scores, **kwargs)


def rewrite(path: Path, mutate, rehash=True):
    """Mutate the JSON payload of a saved file; optionally recompute a valid content hash."""
    data = json.loads(path.read_text())
    mutate(data)
    if rehash:
        body = {k: v for k, v in data.items() if k != "content_sha256"}
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
        data["content_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(data))


def test_fit_rejects_small_corpus():
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.fit(
            [0.1] * 199,
            expert_id="x",
            expert_version="1",
            domain="d",
            corpus_id="c",
            frozen_at="2026-12-01",
            item_sha256={f"{i}" for i in range(199)},
        )


def test_evaluate_marginal_and_conditional():
    cal = make()
    p, e = cal.evaluate(10.0)
    assert p == pytest.approx(1 / 301) and e > 6.9
    pc, ec = cal.evaluate(10.0, mode="conditional", delta=1e-3)
    assert pc > p and ec < e


def test_save_load_roundtrip_and_tamper_detection(tmp_path):
    cal = make()
    f = tmp_path / "heuristic-text__text-en-general.json"
    cal.save(f)
    assert HumanNullCalibrator.load(f) == cal
    data = json.loads(f.read_text())
    data["scores"][0] = -5.0
    f.write_text(json.dumps(data))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_store_skips_tampered_and_finds_valid(tmp_path):
    make().save(tmp_path / "heuristic-text__text-en-general.json")
    (tmp_path / "broken__x.json").write_text("{not json")
    store = CalibrationStore(tmp_path)
    assert store.load_all() == ["broken__x.json"]
    assert store.get("heuristic-text", "text:en:general") is not None
    assert store.get("heuristic-text", "text:id:formal") is None and len(store) == 1


# ---- fit validation -------------------------------------------------------------------------


def test_fit_sorts_scores_ascending():
    scores = [float(i) for i in range(300)][::-1]
    cal = HumanNullCalibrator.fit(
        scores,
        expert_id="x",
        expert_version="1",
        domain="d",
        corpus_id="c",
        frozen_at="2026-12-01",
        item_sha256={f"{i}" for i in range(300)},
    )
    assert list(cal.scores) == sorted(scores)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_fit_rejects_non_finite(bad):
    scores = [i / 300 for i in range(300)]
    scores[7] = bad
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.fit(
            scores,
            expert_id="x",
            expert_version="1",
            domain="d",
            corpus_id="c",
            frozen_at="2026-12-01",
            item_sha256={f"{i}" for i in range(300)},
        )


def test_fit_rejects_item_hash_count_mismatch():
    with pytest.raises(CalibrationError):
        make(item_sha256={f"{i}" for i in range(299)})


@pytest.mark.parametrize("bad", ["not-a-date", "2026-13-01", "", "01/12/2026"])
def test_fit_rejects_invalid_frozen_at(bad):
    with pytest.raises(CalibrationError):
        make(frozen_at=bad)


@pytest.mark.parametrize("field", ["expert_id", "domain", "corpus_id"])
def test_fit_rejects_empty_identifiers(field):
    with pytest.raises(CalibrationError):
        make(**{field: ""})


def test_fit_embeddings_length_mismatch():
    with pytest.raises(CalibrationError):
        make(embeddings=np.zeros((10, 4)))


def test_ood_is_none_without_embeddings():
    assert make().ood is None


# ---- evaluate -------------------------------------------------------------------------------


def test_evaluate_rejects_bad_input():
    cal = make()
    with pytest.raises(ValueError):
        cal.evaluate(0.5, mode="bogus")  # type: ignore[arg-type]
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cal.evaluate(bad)


# ---- persistence ----------------------------------------------------------------------------


def test_ood_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    cal = make(embeddings=rng.normal(size=(300, 4)))
    assert cal.ood is not None
    f = tmp_path / "c.json"
    cal.save(f)
    loaded = HumanNullCalibrator.load(f)
    assert loaded == cal
    assert loaded.ood is not None and loaded.ood.to_dict() == cal.ood.to_dict()
    # equality must be sensitive to the OOD detector
    other = make(embeddings=rng.normal(size=(300, 4)))
    assert other != cal


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path):
    cal = make()
    f = tmp_path / "c.json"
    cal.save(f)
    cal.save(f)  # overwrite
    assert [p.name for p in tmp_path.iterdir()] == ["c.json"]
    payload = json.loads(f.read_text())
    assert payload["schema"] == "agd.calibration/1"
    assert payload["item_sha256"] == sorted(payload["item_sha256"])


def test_load_rejects_wrong_schema(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.update(schema="agd.calibration/2"))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_missing_key(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.pop("domain"))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_missing_hash(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.pop("content_sha256"), rehash=False)
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_non_ascending_scores_even_with_valid_hash(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)

    def swap(d):
        d["scores"][0], d["scores"][1] = d["scores"][1], d["scores"][0]

    rewrite(f, swap)
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_fit_invariant_violations_with_valid_hash(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.update(scores=d["scores"][:10]))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)
    make().save(f)
    rewrite(f, lambda d: d.update(frozen_at="nope"))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_malformed_ood_with_valid_hash(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.update(ood={"reference": "garbage"}))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_unreadable_and_non_object(tmp_path):
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(tmp_path / "missing.json")
    f = tmp_path / "list.json"
    f.write_text("[1, 2, 3]")
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)
    g = tmp_path / "bin.json"
    g.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(g)


# ---- store ----------------------------------------------------------------------------------


def test_calibration_filename():
    assert calibration_filename("heuristic-text", "text:en:general") == (
        "heuristic-text__text-en-general.json"
    )


def test_store_missing_directory(tmp_path):
    store = CalibrationStore(tmp_path / "nope")
    assert store.load_all() == []
    assert len(store) == 0 and store.get("a", "b") is None


def test_store_keys_by_content_not_filename(tmp_path):
    make().save(tmp_path / "totally-unrelated-name.json")
    store = CalibrationStore(tmp_path)
    assert store.load_all() == []
    assert store.get("heuristic-text", "text:en:general") is not None


def test_store_duplicate_expert_domain_rejects_both(tmp_path):
    make().save(tmp_path / "a.json")
    make(corpus_id="other").save(tmp_path / "b.json")
    make(domain="text:id:formal").save(tmp_path / "c.json")
    store = CalibrationStore(tmp_path)
    assert store.load_all() == ["a.json", "b.json"]
    assert store.get("heuristic-text", "text:en:general") is None
    assert store.get("heuristic-text", "text:id:formal") is not None
    assert len(store) == 1


def test_store_reload_is_idempotent_and_rejects_sorted(tmp_path):
    make().save(tmp_path / "ok.json")
    (tmp_path / "z.json").write_text("nope")
    (tmp_path / "b.json").write_text("nope")
    (tmp_path / "ignored.txt").write_text("nope")
    store = CalibrationStore(tmp_path)
    assert store.load_all() == ["b.json", "z.json"]
    assert store.load_all() == ["b.json", "z.json"] and len(store) == 1


# ---- hostile-input regression (deeply nested JSON) ------------------------------------------

_DEEP_PAYLOADS = [b"[" * 100000, b'{"a":' * 100000]


@pytest.mark.parametrize("payload", _DEEP_PAYLOADS)
def test_load_rejects_deeply_nested_json(tmp_path, payload):
    f = tmp_path / "deep.json"
    f.write_bytes(payload)
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


@pytest.mark.parametrize("payload", _DEEP_PAYLOADS)
def test_store_survives_deeply_nested_json_file(tmp_path, payload):
    make().save(tmp_path / "ok.json")
    (tmp_path / "deep.json").write_bytes(payload)
    store = CalibrationStore(tmp_path)
    assert store.load_all() == ["deep.json"]
    assert store.get("heuristic-text", "text:en:general") is not None and len(store) == 1


def test_load_rejects_nested_just_under_parse_limit_in_ood(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)

    def nest(d):
        deep: object = 1
        for _ in range(900):
            deep = [deep]
        d["ood"] = {"reference": deep}

    rewrite(f, nest)  # valid hash, hostile structure; must fail closed as CalibrationError
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


# ---- final-review fixes: min_units, domain validation, content hash, file mode --------------


def test_min_units_defaults_to_one_and_roundtrips(tmp_path):
    assert make().min_units == 1
    cal = make(min_units=150)
    f = tmp_path / "c.json"
    cal.save(f)
    data = json.loads(f.read_text())
    assert data["min_units"] == 150 and data["schema"] == "agd.calibration/1"
    loaded = HumanNullCalibrator.load(f)
    assert loaded == cal and loaded.min_units == 150
    assert loaded != make(min_units=149)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "150", None])
def test_min_units_validated(bad):
    with pytest.raises(CalibrationError):
        make(min_units=bad)


def test_min_units_is_covered_by_content_hash(tmp_path):
    f = tmp_path / "c.json"
    make(min_units=150).save(f)
    rewrite(f, lambda d: d.update(min_units=1), rehash=False)
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_file_without_min_units(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.pop("min_units"))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


def test_load_rejects_invalid_min_units_with_valid_hash(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    rewrite(f, lambda d: d.update(min_units=0))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)


@pytest.mark.parametrize("bad", ["../../etc/x", "a/b", "a b", "x" * 65, "text:en\n"])
def test_domain_validated(bad):
    with pytest.raises(CalibrationError):
        make(domain=bad)


def test_content_sha256_matches_saved_document(tmp_path):
    cal = make(min_units=150)
    f = tmp_path / "c.json"
    cal.save(f)
    data = json.loads(f.read_text())
    assert cal.content_sha256 == data["content_sha256"]
    assert HumanNullCalibrator.load(f).content_sha256 == cal.content_sha256
    assert make(min_units=151).content_sha256 != cal.content_sha256


def test_saved_file_is_world_readable_0644(tmp_path):
    f = tmp_path / "c.json"
    make().save(f)
    assert f.stat().st_mode & 0o777 == 0o644
