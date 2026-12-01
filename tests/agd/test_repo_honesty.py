import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_registry_has_no_unmeasured_metrics():
    for m in json.loads((ROOT / "models/registry.json").read_text())["models"]:
        if "performance" in m:
            assert m["status"] == "measured" and (ROOT / m["eval_report"]).exists()


def test_unverified_claims_removed():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for claim in ["Evaluated on 500+ samples", "**Detected**", "| Low |", "27 independent"]:
        assert claim not in readme
    assert "python -m agd.eval" in readme


def test_random_benchmark_removed():
    assert not (ROOT / "tools/benchmark.py").exists()
    assert not (ROOT / "legacy/tools/benchmark.py").exists()
    assert (ROOT / "legacy/README.md").exists()
