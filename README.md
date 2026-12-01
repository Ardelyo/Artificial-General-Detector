# Artificial General Detector

<div align="center">

<img src="docs/agd_logo.png" alt="AGD Logo" width="120"/>

**An evidence engine for judging whether content is machine-generated.**  
Calibrated against a frozen human corpus. It reports evidence, not verdicts.

[![License: MIT](https://img.shields.io/badge/License-MIT-black?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-black?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Gateway-black?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Made in Indonesia](https://img.shields.io/badge/Made%20in-Indonesia-cc0001?style=flat-square)](https://github.com/Ardelyo)

</div>

---

## Status: AGD 3.0 is under re-evaluation

AGD 3.0 (`3.0.0a0`) is an alpha rebuild. **It has no measured accuracy yet.** The earlier
AGD 2.x benchmark numbers were produced by tools that silently substituted placeholder data
and tuned thresholds on the test set, so they were withdrawn. See
[the audit](docs/reports/AGD_Audit_and_General_Detector_Concept.md) (sections 3.2 to 3.4 and
3.11). Any future number will come from `python -m agd.eval` on a labelled, hash-pinned
manifest, and will be published together with its report file.

What exists today:

- Ingest with streaming size limits and magic-byte sniffing.
- Human-null calibration, e-values, an evidence ledger, abstention, and the report builder.
- A FastAPI gateway and the evaluation harness (`python -m agd.eval`).
- One **experimental** heuristic text expert. Its accuracy is unmeasured.

What is planned and does **not** exist yet: the provenance and watermark router, modern text,
image, speech and video experts, the orchestrator, and the context tier.

---

## Overview

AGD 3.0 is an **evidence engine**, not an "AI or human" classifier. Each detector score is
converted to a conformal p-value against a frozen human corpus, then to an e-value. **Provided
the human content being judged is exchangeable with that frozen human corpus** (same population
and domain, same text normalization, same expert version, same minimum length), this keeps the
false-accusation rate at or below the chosen level alpha, however good or bad the detector is.
The guarantee is marginal (on average over the draw of the calibration corpus) and does not
hold for content from a population the corpus does not represent. A better detector only adds
power. Evidence from many units is combined in a ledger. The ledger never multiplies e-values
marked as marginal (which is what the gateway produces today); it averages them instead.

**Calibration size limits what one item can show.** With n calibration items the smallest
conformal p-value is 1/(n+1), so a single item can reach at most E = e(1/(n+1)): about 6.9 for
n = 200 and 20.8 for n = 1000. `ELEVATED` (E >= 4) needs n >= 83, `AI_EVIDENCE` at the default
alpha_triage = 0.01 needs n >= 8111, and `STRONG_AI_EVIDENCE` is never reached by a single item;
it requires accumulation across units. Every report that uses a calibration states its maximum
attainable single-item E in `limitations`, and `python -m agd.eval run` warns when
`AI_EVIDENCE` is unreachable. Reported e-values are capped at 1e300 (a larger combined value is
reported as 1e300).

Results are reported as one of five bands:

| Band | Meaning |
|------|---------|
| `STRONG_AI_EVIDENCE` | E >= 1/alpha_decision (default 10^4). Enough for a process that affects people, still with human review. |
| `AI_EVIDENCE` | E >= 1/alpha_triage (default 10^2). Enough for triage or moderation. Needs a calibration of n >= 8111 for a single item. |
| `ELEVATED` | E >= 4. A signal worth a review. **Not** evidence. |
| `NO_EVIDENCE` | E < 4. No evidence found at this level. **Not** a statement that the content is human. |
| `ABSTAINED` | The system declines to judge, with a stated reason (uncalibrated domain, input too short, out of distribution). |

AGD **never certifies content as human-made without verified provenance.** A low score is
`NO_EVIDENCE`, nothing more. A domain with no frozen calibration abstains instead of falling
back silently. The full design is in
[the AGD 3.0 spec](docs/superpowers/specs/2026-12-01-agd-3-system-design.md).

---

## Architecture

Layers marked **[exists]** are in this repository. Layers marked **[planned]** are specified in
the spec but not built.

```
  API / SDK / Web
        |
        v
  L0 INGEST      magic bytes, streaming size limits, SHA-256            [exists]
        |
        +--> L1 VERIFY-THE-REAL    C2PA, CAWG, signatures               [planned]
        +--> L2 WATERMARK ROUTER   decoders with payload checks         [planned]
        +--> L3 PASSIVE EXPERTS    text, image, speech, video           [one experimental
        |                                                                text heuristic]
        +--> L4 ORCHESTRATOR       tool-calling, cited claims           [planned]
        +--> L5 CONTEXT TIER       account, session, campaign evidence  [planned]
        |
        v
  L6 CALIBRATION   conformal p-value -> e-value, OOD, abstain           [exists]
        |
        v
  L7 EVIDENCE LEDGER   combines e-values, anytime-valid                 [exists]
        |
        v
  L8 REPORT   band, e-value, abstain reason, versions (agd.report/1)    [exists]

  Gateway (FastAPI)  [exists]        Evaluation harness (agd.eval)  [exists]
```

---

## Legacy heuristics (not decision logic)

The AGD 2.x modules in `modules/` (text, image, audio, video) and the engines
`modules/deep_image_forensics.py` and `modules/deep_text_forensics.py` contain a set of
hand-written image and text heuristics (ELA, JPEG ghost, SRM filters, DCT and FFT statistics,
perplexity proxies, burstiness, stylometry and others). These are **unvalidated features**.
In the audit they were shown to track file format and processing rather than generation. They
are not used by the AGD 3.0 gateway and must not be read as detectors. Their documentation and
benchmark scripts are kept for history only (see `legacy/README.md`).

---

## Quick Start

**Requirements:** Python 3.11+

```bash
# Install the package with development tools
pip install -e ".[dev]"

# Run the test suite and the linter
python -m pytest
ruff check agd tests/agd

# Build a frozen human-null calibration from a human manifest (JSONL, hash-pinned)
python -m agd.eval calibrate --expert heuristic-text --manifest human.jsonl \
    --domain text:en:general --corpus-id my-human-corpus --frozen-at 2026-12-01 \
    --out calibrations/

# Evaluate the expert on a labelled test manifest against that calibration
python -m agd.eval run --expert heuristic-text --manifest test.jsonl \
    --calibration calibrations/heuristic-text__text-en-general.json --out reports/eval.json

# Start the gateway on port 8000
uvicorn core.main:app --port 8000
```

Each manifest line needs `id`, `sha256`, `label` (`human` or `ai`), `domain` and `source`, plus
exactly one of `text` or `path`. The harness fails loudly on missing or mismatched data and
never substitutes placeholders. `calibrate` drops human items the gateway would abstain on as
too short (fewer than 150 words for text), records that minimum in the calibration file, and
refuses to overwrite an existing calibration file unless `--force` is given. `run` applies the
same filter and reports how many items it dropped, the human flag rate with a Clopper-Pearson
95% upper bound, and whether `AI_EVIDENCE` is reachable with the calibration size.

**Docker:**

```bash
docker compose up
```

This builds the root `Dockerfile` and starts the gateway on port 8000, mounting
`./calibrations` read-only. The container runs as an unprivileged user and has a health check
on `/v1/health`.

---

## Repository Structure

```
.
├── agd/                            # AGD 3.0 package
│   ├── ingest/                     # magic-byte sniffing, size limits
│   ├── core/                       # calibration, e-values, ledger, abstention, report
│   ├── experts/                    # Expert protocol, registry, heuristic text expert
│   ├── gateway/                    # FastAPI app and evidence pipeline
│   └── eval/                       # manifests, metrics, harness, CLI
├── core/main.py                    # entry point: uvicorn core.main:app
├── calibrations/                   # frozen human-null calibrations
├── models/registry.json            # expert registry (status: planned / experimental / measured)
├── tests/agd/                      # test suite
├── docs/
│   ├── superpowers/                # AGD 3.0 spec and plans
│   └── reports/                    # audit (current) and legacy reports (history only)
├── legacy/tools/                   # AGD 2.x benchmark scripts, invalid, history only
├── modules/                        # AGD 2.x heuristic modules, legacy
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

---

## Design Principles

**1. Evidence, not verdicts.**
Every expert produces a calibrated e-value. Output is a band with a reason, never a bare
"AI" or "human".

**2. No "human" label without authentic provenance.**
A low score means `NO_EVIDENCE`. Only verified provenance can establish authenticity, and it
is reported separately.

**3. Frozen human null.**
Each expert version and domain is calibrated on a timestamped human corpus. An uncalibrated
domain abstains, and so does a calibration made for a different expert version. There is no
silent fallback.

**4. Abstention is a valid answer.**
The system declines to judge when the domain is uncalibrated, the input is too short, or the
input is out of distribution.

**5. Reproducible and honest about measurement.**
Loaders fail loudly. Reports record the expert and normalization versions, the calibration
corpus id, and the content hash of the calibration file used
(`calibration_sha256:<expert>:<domain>` in `versions`). Nothing is claimed that
`python -m agd.eval` has not measured.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, module architecture, and pull request guidelines.

---

## References

1. Solaiman, I. et al. (2019). *Release Strategies and the Social Impacts of Language Model Fine-Tuning.* OpenAI.
2. Mitchell, E. et al. (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.* ICML 2023.
3. Bird, J.J. & Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images.* IEEE Access.
4. Fridrich, J. & Kodovsky, J. (2012). *Rich Models for Steganalysis of Digital Images.* IEEE TIFS.
5. Wang, S.Y. et al. (2020). *CNN-generated images are surprisingly easy to spot... for now.* CVPR 2020.
6. Jung, T. et al. (2022). *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks.* ICASSP 2022.
7. Todisco, M. et al. (2019). *ASVspoof 2019.* Interspeech.
8. Frank, J. et al. (2020). *Leveraging Frequency Analysis for Deep Fake Image Recognition.* ICML 2020.
9. Guo, C. et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection (HC3).* arXiv.
10. Zhong, Y. et al. (2023). *Rich and Poor Texture Contrast: A Simple yet Effective Approach for AI-Generated Image Detection.* arXiv.

---

## License

Released under the [MIT License](LICENSE).  
Copyright © 2026 OurCreativity.

---

<div align="center">

Developed by [Ardelyo](https://github.com/Ardelyo) · [OurCreativity](https://github.com/Ardelyo)

**Made in Indonesia.**

</div>