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
