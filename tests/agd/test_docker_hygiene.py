import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_dockerignore_excludes_repo_baggage():
    lines = {
        ln.strip()
        for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    }
    for entry in [".git", ".superpowers", "legacy", "docs", "tests", "research_notes",
                  "reports", "**/__pycache__", ".venv", "**/*.docx", "**/*.png", "**/*.pdf",
                  "**/*.wav", "**/*.gif", "calibrations/*.json"]:
        assert entry in lines, entry
    for needed in ["agd", "core", "pyproject.toml"]:  # the image must still build and start
        assert needed not in lines


def test_dockerfile_runs_unprivileged_with_healthcheck():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    users = [ln.split()[1] for ln in text.splitlines() if ln.startswith("USER ")]
    assert users and users[-1] not in ("root", "0")
    assert "HEALTHCHECK" in text and "http://127.0.0.1:8000/v1/health" in text
    assert "urllib" in text
    assert "core.main:app" in text
