# Contributing to AGD

> **Notice:** this document describes the legacy AGD 2.x heuristics; its figures were not validated. See [the audit](docs/reports/AGD_Audit_and_General_Detector_Concept.md).

Thank you for your interest in contributing to the Artificial General Detector (AGD) project!

## How to Contribute

1. **Fork** the repository.
2. Create a new **feature branch** (`git checkout -b feature/my-improvement`).
3. Make your changes and ensure all tests pass.
4. Submit a **Pull Request** with a clear description.

## Development Setup

```bash
pip install fastapi pydantic numpy transformers scipy pillow scikit-learn pandas python-docx matplotlib
```

## Code Style

- Use Python type hints consistently.
- Follow PEP 8 guidelines.
- Add docstrings to all public functions.

## Module Architecture

Each detection module lives in `modules/agd-{modality}/main.py` and must expose:
- A `FastAPI` app instance.
- A `/analyze` POST endpoint returning a score between 0.0 and 1.0.

## Reporting Issues

Open a GitHub Issue with:
- Steps to reproduce.
- Expected vs. actual behavior.
- Python version and OS.

## AGD 3.0 development

The sections above describe the legacy 2.x layout. Current work happens in the `agd/` package:

```bash
pip install -e ".[dev]"
python -m pytest            # tests live in tests/agd/
ruff check agd tests/agd    # line length 100
```

The design is in [the spec](docs/superpowers/specs/2026-12-01-agd-3-system-design.md) and the
plan under `docs/superpowers/plans/`. Do not publish accuracy figures that were not produced by
`python -m agd.eval`. The old benchmark scripts live in `legacy/` and are not valid evidence.

---
*Maintained by OurCreativity (Admin: Ardelyo)*
