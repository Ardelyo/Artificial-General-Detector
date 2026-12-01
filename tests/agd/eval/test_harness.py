import hashlib
import json

import pytest

from agd.eval.__main__ import main
from agd.eval.harness import LeakageError, calibrate_expert, evaluate_expert
from agd.eval.manifest import ManifestError, ManifestItem
from agd.experts.heuristic_text import HeuristicTextExpert

DOMAIN = "text:en:general"


def items(prefix, label, n):
    out = []
    for i in range(n):
        t = f"{prefix} sample {i} " + " ".join(f"tok{(i * j) % 311}" for j in range(160))
        out.append(
            ManifestItem(
                id=f"{prefix}{i}",
                sha256=hashlib.sha256(t.encode()).hexdigest(),
                label=label,
                domain=DOMAIN,
                source="unit",
                text=t,
                path=None,
            )
        )
    return out


def test_calibrate_then_evaluate_and_leakage_guard():
    ex = HeuristicTextExpert()
    cal_items = items("cal", "human", 220)
    cal = calibrate_expert(ex, cal_items, domain=DOMAIN, corpus_id="u", frozen_at="2026-12-01")
    res = evaluate_expert(ex, items("testh", "human", 60) + items("testa", "ai", 60), cal)
    assert res["n"] == 120 and 0.0 <= res["auroc"] <= 1.0 and res["calibration_corpus"] == "u"
    with pytest.raises(LeakageError):
        evaluate_expert(ex, cal_items[:10] + items("testa", "ai", 5), cal)


def test_result_shape_and_json_serializable():
    ex = HeuristicTextExpert()
    cal = calibrate_expert(
        ex, items("cal", "human", 200), domain=DOMAIN, corpus_id="u", frozen_at="2026-12-01"
    )
    res = evaluate_expert(ex, items("th", "human", 30) + items("ta", "ai", 20), cal)
    assert set(res) == {
        "n",
        "n_human",
        "n_ai",
        "auroc",
        "auroc_ci",
        "tpr_at_1pct_fpr",
        "tpr_at_1pct_fpr_ci",
        "tpr_at_0_1pct_fpr",
        "human_flag_rate_at_alpha_triage",
        "expert_id",
        "expert_version",
        "calibration_corpus",
        "human_flag_rate_at_alpha_triage_ci_upper",
        "human_elevated_rate",
        "n_calibration",
        "max_attainable_e",
        "ai_evidence_reachable",
        "n_dropped_below_min_units",
        "min_units",
    }
    assert (res["n_human"], res["n_ai"]) == (30, 20)
    assert isinstance(res["auroc_ci"], list) and len(res["auroc_ci"]) == 2
    assert isinstance(res["tpr_at_1pct_fpr_ci"], list)
    assert res["expert_id"] == "heuristic-text"
    assert 0.0 <= res["human_flag_rate_at_alpha_triage"] <= 1.0
    json.dumps(res)


def test_calibration_rejects_ai_items_and_small_corpus():
    ex = HeuristicTextExpert()
    with pytest.raises(ManifestError):
        calibrate_expert(
            ex,
            items("cal", "human", 220) + items("a", "ai", 1),
            domain=DOMAIN,
            corpus_id="u",
            frozen_at="2026-12-01",
        )
    with pytest.raises(ManifestError):
        calibrate_expert(
            ex, items("cal", "human", 50), domain=DOMAIN, corpus_id="u", frozen_at="2026-12-01"
        )
    with pytest.raises(ManifestError):  # right count but wrong domain
        calibrate_expert(
            ex, items("cal", "human", 220), domain="other", corpus_id="u", frozen_at="2026-12-01"
        )


def test_evaluate_requires_both_classes_and_matching_domain():
    ex = HeuristicTextExpert()
    cal = calibrate_expert(
        ex, items("cal", "human", 200), domain=DOMAIN, corpus_id="u", frozen_at="2026-12-01"
    )
    with pytest.raises(ManifestError):
        evaluate_expert(ex, items("th", "human", 10), cal)
    wrong = items("tw", "ai", 3)
    wrong[0] = ManifestItem(**{**wrong[0].__dict__, "domain": "other"})
    with pytest.raises(ValueError):
        evaluate_expert(ex, items("th", "human", 10) + wrong, cal)


def _write_manifest(path, its):
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": i.id,
                    "sha256": i.sha256,
                    "label": i.label,
                    "domain": i.domain,
                    "source": i.source,
                    "text": i.text,
                }
            )
            for i in its
        )
    )


def _calibrate_cli(tmp_path, cal_items):
    cal_manifest = tmp_path / "cal.jsonl"
    _write_manifest(cal_manifest, cal_items)
    out_dir = tmp_path / "cals"
    code = main(
        [
            "calibrate",
            "--expert",
            "heuristic-text",
            "--manifest",
            str(cal_manifest),
            "--domain",
            DOMAIN,
            "--corpus-id",
            "u",
            "--frozen-at",
            "2026-12-01",
            "--out",
            str(out_dir),
        ]
    )
    return code, out_dir


def test_cli_end_to_end(tmp_path, capsys):
    code, out_dir = _calibrate_cli(tmp_path, items("cal", "human", 210))
    assert code == 0
    files = list(out_dir.glob("*.json"))
    assert [f.name for f in files] == ["heuristic-text__text-en-general.json"]
    test_manifest = tmp_path / "test.jsonl"
    _write_manifest(test_manifest, items("th", "human", 40) + items("ta", "ai", 40))
    report = tmp_path / "report.json"
    code = main(
        [
            "run",
            "--expert",
            "heuristic-text",
            "--manifest",
            str(test_manifest),
            "--calibration",
            str(files[0]),
            "--out",
            str(report),
        ]
    )
    assert code == 0
    data = json.loads(report.read_text())
    assert data["n"] == 80 and data["calibration_corpus"] == "u"
    assert "auroc" in data and "auroc_ci" in data
    assert capsys.readouterr().out.strip()


def test_cli_leakage_exit_code(tmp_path, capsys):
    cal_items = items("cal", "human", 210)
    code, out_dir = _calibrate_cli(tmp_path, cal_items)
    assert code == 0
    test_manifest = tmp_path / "test.jsonl"
    _write_manifest(test_manifest, cal_items[:5] + items("ta", "ai", 5))
    code = main(
        [
            "run",
            "--expert",
            "heuristic-text",
            "--manifest",
            str(test_manifest),
            "--calibration",
            str(next(out_dir.glob("*.json"))),
            "--out",
            str(tmp_path / "r.json"),
        ]
    )
    assert code == 1
    err = capsys.readouterr().err
    assert "leak" in err.lower() and "Traceback" not in err
    assert not (tmp_path / "r.json").exists()


def test_cli_calibration_with_ai_items_fails(tmp_path, capsys):
    code, _ = _calibrate_cli(tmp_path, items("cal", "human", 210) + items("a", "ai", 2))
    assert code == 1
    assert capsys.readouterr().err


def test_cli_missing_manifest_and_unknown_expert(tmp_path, capsys):
    code = main(
        [
            "run",
            "--expert",
            "heuristic-text",
            "--manifest",
            str(tmp_path / "nope.jsonl"),
            "--calibration",
            str(tmp_path / "nope.json"),
            "--out",
            str(tmp_path / "r.json"),
        ]
    )
    assert code == 1
    code = main(
        [
            "calibrate",
            "--expert",
            "nope",
            "--manifest",
            "m",
            "--domain",
            "d",
            "--corpus-id",
            "c",
            "--frozen-at",
            "2026-12-01",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 2
    assert "nope" in capsys.readouterr().err


def test_cli_usage_error_returns_2(capsys):
    assert main([]) == 2
    assert main(["calibrate"]) == 2



# ---- final review: min_units filter, validity metrics, CLI guards -----------------------------

import logging

from agd.core.calibration import HumanNullCalibrator
from agd.core.evalue import p_to_e
from agd.eval.metrics import clopper_pearson_upper


def sized_items(prefix, label, n, words):
    out = []
    for i in range(n):
        t = f"{prefix} {i} " + " ".join(f"tok{(i * j) % 311}" for j in range(words - 2))
        out.append(ManifestItem(id=f"{prefix}{i}", sha256=hashlib.sha256(t.encode()).hexdigest(),
                                label=label, domain=DOMAIN, source="unit", text=t, path=None))
    return out


def test_calibration_drops_items_below_min_units_and_records_it(caplog):
    ex = HeuristicTextExpert()
    long_items = sized_items("long", "human", 210, 160)
    short_items = sized_items("short", "human", 40, 50)
    with caplog.at_level(logging.INFO, logger="agd.eval.harness"):
        cal = calibrate_expert(ex, long_items + short_items, domain=DOMAIN, corpus_id="u",
                               frozen_at="2026-12-01")
    assert cal.min_units == 150 and len(cal.scores) == 210
    assert cal.item_sha256 == {i.sha256 for i in long_items}
    assert any("dropped 40" in rec.getMessage() for rec in caplog.records)


def test_calibration_fails_when_too_few_items_survive_the_filter():
    ex = HeuristicTextExpert()
    its = sized_items("long", "human", 150, 160) + sized_items("short", "human", 100, 50)
    with pytest.raises(ManifestError, match="min_units|150"):
        calibrate_expert(ex, its, domain=DOMAIN, corpus_id="u", frozen_at="2026-12-01")


def test_evaluate_applies_the_same_filter_and_reports_drops():
    ex = HeuristicTextExpert()
    cal = calibrate_expert(ex, sized_items("cal", "human", 210, 160), domain=DOMAIN,
                           corpus_id="u", frozen_at="2026-12-01")
    test = (sized_items("th", "human", 30, 160) + sized_items("ta", "ai", 20, 160)
            + sized_items("sh", "human", 7, 20) + sized_items("sa", "ai", 3, 20))
    res = evaluate_expert(ex, test, cal)
    assert res["n_dropped_below_min_units"] == 10 and res["min_units"] == 150
    assert (res["n"], res["n_human"], res["n_ai"]) == (50, 30, 20)


def test_evaluate_validity_metrics():
    ex = HeuristicTextExpert()
    cal = calibrate_expert(ex, items("cal", "human", 200), domain=DOMAIN, corpus_id="u",
                           frozen_at="2026-12-01")
    res = evaluate_expert(ex, items("th", "human", 30) + items("ta", "ai", 20), cal)
    assert res["n_calibration"] == 200
    assert res["max_attainable_e"] == pytest.approx(p_to_e(1 / 201))
    assert res["ai_evidence_reachable"] is False
    k = round(res["human_flag_rate_at_alpha_triage"] * 30)
    assert res["human_flag_rate_at_alpha_triage_ci_upper"] == pytest.approx(
        clopper_pearson_upper(k, 30))
    assert 0.0 <= res["human_elevated_rate"] <= 1.0
    json.dumps(res)


def test_ai_evidence_reachable_with_large_calibration():
    class Toy:
        expert_id, version, modality, status = "toy", "1", HeuristicTextExpert.modality, "x"

        def analyze(self, payload):
            from agd.core.evidence import ExpertOutput
            return ExpertOutput(expert_id="toy", expert_version="1",
                                raw_score=float(payload.split()[1]), n_units=200)

    n = 8111
    cal = HumanNullCalibrator.fit([i / n for i in range(n)], expert_id="toy", expert_version="1",
                                  domain=DOMAIN, corpus_id="big", frozen_at="2026-12-01",
                                  item_sha256={f"{i:064x}" for i in range(n)})

    def mk(prefix, label, score):
        t = f"{prefix} {score}"
        return ManifestItem(id=t, sha256=hashlib.sha256(t.encode()).hexdigest(), label=label,
                            domain=DOMAIN, source="u", text=t, path=None)

    test = [mk(f"h{i}", "human", 0.5) for i in range(9)] + [mk("hx", "human", 2.0)]
    test += [mk(f"a{i}", "ai", 2.0) for i in range(5)]
    res = evaluate_expert(Toy(), test, cal)
    assert res["ai_evidence_reachable"] is True and res["max_attainable_e"] >= 100
    assert res["human_flag_rate_at_alpha_triage"] == pytest.approx(0.1)
    assert res["human_elevated_rate"] == pytest.approx(0.1)
    assert res["human_flag_rate_at_alpha_triage_ci_upper"] == pytest.approx(
        clopper_pearson_upper(1, 10))


def test_cli_run_warns_when_ai_evidence_unreachable(tmp_path, capsys):
    code, out_dir = _calibrate_cli(tmp_path, items("cal", "human", 210))
    assert code == 0
    test_manifest = tmp_path / "test.jsonl"
    _write_manifest(test_manifest, items("th", "human", 20) + items("ta", "ai", 20))
    code = main(["run", "--expert", "heuristic-text", "--manifest", str(test_manifest),
                 "--calibration", str(next(out_dir.glob("*.json"))),
                 "--out", str(tmp_path / "r.json")])
    assert code == 0
    err = capsys.readouterr().err
    assert "WARNING" in err and "AI_EVIDENCE" in err and "n=210" in err


def _cal_args(manifest, out, domain=DOMAIN, extra=()):
    return ["calibrate", "--expert", "heuristic-text", "--manifest", str(manifest),
            "--domain", domain, "--corpus-id", "u", "--frozen-at", "2026-12-01",
            "--out", str(out), *extra]


def test_cli_calibrate_reports_dropped_items(tmp_path, capsys):
    m = tmp_path / "cal.jsonl"
    _write_manifest(m, sized_items("long", "human", 205, 160) + sized_items("s", "human", 4, 10))
    assert main(_cal_args(m, tmp_path / "cals")) == 0
    err = capsys.readouterr().err
    assert "dropped 4" in err and "150" in err


@pytest.mark.parametrize("domain", ["../../etc/x", "a/b", "..", "a b", "x" * 65])
def test_cli_calibrate_rejects_invalid_domain(tmp_path, capsys, domain):
    m = tmp_path / "cal.jsonl"
    _write_manifest(m, items("cal", "human", 210))
    out = tmp_path / "cals"
    assert main(_cal_args(m, out, domain=domain)) == 1
    assert "invalid domain" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*__*.json"))


def test_cli_calibrate_rejects_unsafe_expert_id(tmp_path, capsys, monkeypatch):
    import agd.eval.__main__ as cli
    from agd.experts.registry import ExpertRegistry

    class Evil(HeuristicTextExpert):
        expert_id = "../evil"

    def reg():
        r = ExpertRegistry(); r.register(Evil()); return r

    monkeypatch.setattr(cli, "_default_registry", reg)
    m = tmp_path / "cal.jsonl"
    _write_manifest(m, items("cal", "human", 210))
    code = main(["calibrate", "--expert", "../evil", "--manifest", str(m), "--domain", DOMAIN,
                 "--corpus-id", "u", "--frozen-at", "2026-12-01", "--out", str(tmp_path / "c")])
    assert code == 1 and "expert" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.json"))


def test_cli_calibrate_refuses_to_overwrite_without_force(tmp_path, capsys):
    m = tmp_path / "cal.jsonl"
    _write_manifest(m, items("cal", "human", 210))
    out = tmp_path / "cals"
    assert main(_cal_args(m, out)) == 0
    target = out / "heuristic-text__text-en-general.json"
    before = target.read_bytes()
    capsys.readouterr()
    _write_manifest(m, items("cal2", "human", 220))
    assert main(_cal_args(m, out)) == 1
    err = capsys.readouterr().err
    assert str(target) in err and "--force" in err
    assert target.read_bytes() == before
    assert main(_cal_args(m, out, extra=["--force"])) == 0
    assert len(HumanNullCalibrator.load(target).scores) == 220
