# Changelog

All notable changes to AGD will be documented in this file.

## [3.0.0a0] — 2026-12-01

### Added
- `agd` package: AGD 3.0 evidence engine (ingest, human-null calibration, e-values, evidence
  ledger, abstention, report builder).
- Gateway built on the evidence pipeline, with one experimental heuristic text expert.
- Evaluation harness and CLI (`python -m agd.eval calibrate|run`) with fail-loud manifests,
  bootstrap confidence intervals and leakage guards.
- CI workflow and the `tests/agd/` suite.

### Changed
- The gateway no longer returns random scores; every result is a calibrated evidence report.
- Benchmark and report tools moved to `legacy/tools/`; their results are not valid evidence.
- `models/registry.json`: legacy models are marked `planned` and carry no metrics.

### Removed
- Unverified benchmark claims (README benchmark tables and figures, registry accuracy figures).
- `tools/benchmark.py` (generated random accuracies).
- Stale `core/Dockerfile` and `core/requirements.txt` (the root `Dockerfile` builds the gateway).

### Security
- Upload size limits enforced while streaming.
- Magic-byte sniffing instead of trusting client MIME types.
- CORS allow-list.

## [2.0.0] — 2026-03-16

### Added
- **Ultra-Deep Image Forensics Engine** (`deep_image_forensics.py`) with 15 techniques:
  Pixel ELA, JPEG Ghost, SRM 5-kernel, DCT Blockwise, FFT Radial, HF Energy, Color Coherence,
  Edge Sharpness, Noise Floor, Patch Grid, Chromatic Aberration, Bit-Plane, Histogram Gaps,
  Texture LBP, Global Stats.
- **Ultra-Deep Text Forensics Engine** (`deep_text_forensics.py`) with 12 techniques:
  Token Perplexity, Sentence RoBERTa, Sliding Entropy, Burstiness, N-gram Heatmap,
  Vocab Fingerprint, Stylometrics, Perplexity Proxy, Positional Entropy, Function Words,
  Transition Density, Sentence Starter Diversity.
- Official Research Paper generator (`generate_research_paper.py`).
- AGD Logo.
- Ultra-Deep Benchmark (`ultra_benchmark.py`).

### Changed
- `agd-text`: Now uses RoBERTa-base-openai-detector + 4-heuristic ensemble.
- `agd-image`: Now uses ELA + FFT + SRM + Color Uniformity ensemble.
- `agd-audio`: Rewritten with MFCC, LFCC, Spectral Flux, ZCR.
- `agd-video`: Enhanced with temporal frame diff, motion consistency, frequency consistency.

## [1.0.0] — 2026-03-15

### Added
- Initial release with core modules (text, image, audio, video).
- Orchestrator API Gateway.
- Basic ELA and Burstiness detection.
- Benchmark framework and DOCX report generation.

---
*Maintained by OurCreativity (Admin: Ardelyo)*
