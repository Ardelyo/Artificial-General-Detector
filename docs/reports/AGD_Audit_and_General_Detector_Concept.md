# Artificial General Detector: Full Audit and Concept Report

**Repository:** `Ardelyo/Artificial-General-Detector` (branch audited at commit `284a790`)
**Date:** 2026-12-01
**Audience:** Lead developer / architect
**Scope:** (1) A full technical audit of the current codebase, its claims and its evidence. (2) A first-principles answer to *"Can we build an Artificial General Detector — a multimodal system that detects AI-generated content in every modality and category, including in an AGI era?"* (3) A concrete architecture, model strategy, evaluation protocol and roadmap for doing it properly.

---

## 0. Executive summary

**The verdict, in one paragraph.** The repository is a good *skeleton* and a good *idea*, but it is not yet a detector. The orchestrator API that users would hit returns `random.uniform(0.1, 0.9)` as the score. The individual modules are real code, but they are hand-tuned heuristics with no learned decision boundary. The benchmark evidence behind the README's charts does not hold up: I recomputed the metrics from the committed CSVs. The "SOTA" text run gives **one identical score (0.9687) to all 300 samples** (AUROC = 0.50, coin-flip). The "SOTA" image run flags **every sample as AI** (FPR = 100%, AUROC = 0.45, worse than chance). In both cases the dataset download had silently failed, and the code fell back to placeholder data. The F1 = 0.667 bars in the plot are the score you get by trivially predicting "AI" for everything. The audio/video "validation" labels a piano recording as "Synthetic TTS", and uses a noise-corrupted rotating-globe animation as the "deepfake". The model registry lists accuracies (0.89–0.94) for models and datasets that do not exist in the repo.

**The good news.** The *design principles* in the README are the right ones: interpretability, multi-signal evidence, calibrated uncertainty, modality-specific experts behind one gateway. Those principles are exactly what a serious "general detector" needs. The problem is the execution and the evidence, not the vision.

**On the big question — can a true "Artificial General Detector" exist?** Not in the naive form of *"look at any file and say whether AI made it"*, at least not for frontier generators and adaptive adversaries. There is a hard information-theoretic ceiling: a detector's AUROC is bounded by how statistically different AI output is from human output. Frontier generators drive that difference toward zero. That is the direction an AGI-era world goes in. **But a *general detection system* is buildable**, if you reframe it from a classifier into an **evidence-fusion and provenance platform** with four pillars:

1. **Provenance**: cryptographic proof of origin (C2PA / Content Credentials, signed capture). It proves what is *real*, instead of guessing what is fake.
2. **Watermarks**: cooperative signals embedded by generators (SynthID, AudioSeal, Video Seal, Stable Signature, and others).
3. **Passive forensics**: learned and classical artifact detectors per modality, with localization. This is what AGD has today, but it needs real models.
4. **Context and behavior**: account, network and agent-behavior signals, cross-modal consistency, known-content matching.

The output is fused into **calibrated likelihood ratios with an explicit "inconclusive" band**, not a verdict. Section 5 explains the theory, Section 6 maps the full detection space ("every inch"), Section 7 gives the AGD 2.0 architecture, and Section 9 gives a phased roadmap.

### Top 10 actions, in priority order

| # | Action | Why |
|---|--------|-----|
| 1 | Replace the `random.uniform` scoring in `core/main.py` with real HTTP calls to the modules | The public API currently returns noise |
| 2 | Retract or annotate the README benchmark section, figures and registry metrics until they are re-measured | The committed CSVs contradict them |
| 3 | Make benchmark scripts **fail loudly** when a dataset fails to load. Never fall back to placeholder data | This is the root cause of the invalid results |
| 4 | Build a real evaluation harness: held-out generators, AUROC, TPR@1%FPR, calibration, confidence intervals | Without it, no claim can be checked |
| 5 | Replace the 2019 GPT-2 RoBERTa detector with modern zero-shot (Binoculars / Fast-DetectGPT) plus a trained probe | The 2019 detector does not generalize to modern LLMs |
| 6 | Replace the image heuristics with a frozen vision-foundation-model probe (CLIP/SigLIP/DINOv3 features) trained on format-aligned data | This is the 2024–2026 state of the art for generalization |
| 7 | Add a provenance layer: C2PA verification, metadata, and watermark checks | It is the only evidence that holds up against strong generators |
| 8 | Fix the deployment: the missing `web/` service, module dependencies (numpy, Pillow, transformers absent), ports, upload limits, CORS | `docker compose up` cannot work today |
| 9 | Add tests and CI. Remove committed lock files and Windows-specific logs | Basic hygiene |
| 10 | Reposition the product as an evidence report for human reviewers, not an "AI or not" oracle | This is honest, defensible, and matches the hard limits |

---

## 1. Audit method

1. **Read every source file**: orchestrator, 4 microservices, 2 "deep" engines, 12 tool scripts, Dockerfiles, compose, registry, docs.
2. **Recomputed metrics** from the committed result files (`docs/reports/benchmark_results*.csv`) with an independent pure-Python AUROC/F1 implementation.
3. **Ran empirical probes** against the actual detector code. I fed in controlled inputs: the same real photo in different containers, blank images, noise, human text in different styles, synthetic audio. The aim was to see whether the scores track "AI-ness" or something else.
4. **Checked the claims** in the README, CHANGELOG, registry and reports against the code and data.
5. **Compared against the literature** up to November 2026 (text, image, audio, video detection, watermarking, provenance).

---

## 2. Inventory: what exists today

| Component | File(s) | LOC | What it actually does |
|-----------|---------|-----|-----------------------|
| Orchestrator | `core/main.py` | 125 | FastAPI gateway. **Returns random scores.** Never calls any module (`core/main.py:46-49`, `:81`) |
| Text service | `modules/agd-text/main.py` | 150 | `roberta-base-openai-detector` (2019, GPT-2 era) at 60% weight, plus 4 heuristics (burstiness, entropy, bigram repetition, a "Zipf proxy") |
| Image service | `modules/agd-image/main.py` | 159 | 4 heuristics: ELA, FFT high-frequency ratio, 4-neighbour residual, colour-histogram entropy. Hand-set thresholds and weights |
| Audio service | `modules/agd-audio/main.py` | 264 | From-scratch MFCC/LFCC, spectral flux, ZCR. Variance-based heuristics. WAV only (8/16-bit) |
| Video service | `modules/agd-video/main.py` | 198 | GIF frames only (max 30, resized to 128×128). Frame-difference CV, gradient-ratio "flow", HF consistency, histogram drift |
| Deep text engine | `modules/deep_text_forensics.py` | 534 | 12 "techniques". Two are the same RoBERTa model applied to chunks/sentences. The other 10 are lexical heuristics |
| Deep image engine | `modules/deep_image_forensics.py` | 669 | 15 heuristic "techniques" with hand thresholds |
| Benchmarks | `tools/*.py` | ~2,400 | Data loaders with silent synthetic fallback. `tools/benchmark.py` prints **random** accuracies |
| Registry | `models/registry.json` | 56 | 4 "models" with accuracy/F1 figures. None of these models or datasets exist |
| Deployment | `docker-compose.yml`, Dockerfiles | — | References `./web` (does not exist). Module images do not install numpy/Pillow/transformers |
| Tests | `tests/` | — | Two sample texts, one photo, UTF-16 console logs. **No automated tests** |

The README claims "27 independent detection techniques". In reality: 12 text + 15 image (in the deep engines, which no service exposes), plus 4 + 4 in the audio/video services. Many of these techniques are strongly correlated (several are entropy/variance measures of the same signal), so "independent" is not accurate.

---

## 3. Audit findings

Severity scale: **P0** = invalidates the product or its claims. **P1** = serious correctness or security issue. **P2** = quality or maintainability. **P3** = hygiene.

### 3.1 P0: The orchestrator returns random numbers

`core/main.py:49`:
```python
score = round(random.uniform(0.1, 0.9), 2)
```
`core/main.py:81` does the same for files. The "breakdown" values are arithmetic transforms of that same random number (e.g. `score * 1.1 % 1`). This gateway is the documented entry point (port 8000), and any frontend would talk to it. **Every user-facing result is noise.** The comment on lines 46–47 admits that it is a simulation.

### 3.2 P0: The benchmark evidence is invalid

I recomputed metrics from the committed CSVs:

| Run (file) | n | Distinct scores | AUROC | Accuracy | FPR | What actually happened |
|---|---|---|---|---|---|---|
| SOTA text (`benchmark_results_sota.csv`) | 300 | **1** (all 0.9687) | **0.500** | 0.500 | **1.000** | HC3 download failed. The fallback is `"This is a sample text for testing. " * 30` for **both** labels |
| SOTA image (same file) | 200 | 24 | **0.449** | 0.500 | **1.000** | CIFAKE failed. The fallback is uniform random noise with alternating labels. Every sample scored ~0.82, so all were flagged AI |
| v1 text ensemble (`benchmark_results.csv`) | 300 | 21 | 0.739 | 0.500 | 1.000 | Template-generated "human" vs "AI" strings (`tools/mass_benchmark.py:72-150`). Everything is still flagged AI at the 0.5 threshold |
| v1 image ELA | 200 | 83 | **0.000** | 0.000 | 1.000 | Perfectly *inverted* on its own synthetic data |
| v1 image FFT | 200 | 164 | 1.000 | 0.500 | 1.000 | Separates the synthetic "smooth vs noisy" patterns perfectly. This is meaningless for real AI images |

Consequences:
- `docs/figures/benchmark_plot_sota.png` shows AGD at F1 ≈ 0.667. With 50/50 labels, **that is exactly the F1 of always answering "AI"**. Next to it are GPTZero/ZeroGPT/CIFAKE figures copied from external papers (`PUBLISHED` dict, `tools/mass_benchmark_sota.py:114`). Those were measured on different data, so the comparison is not like-for-like.
- The README statement *"Evaluated on 500+ samples drawn from the HC3 dataset (text) and the CIFAKE image subset"* is contradicted by the committed `source` column, which shows only `synthetic-*`.
- `tools/build_final_report.py:31-50` tries thresholds and score directions **on the test set** until F1 > 0.55. That is test-set tuning, and it inflates any reported number.
- `tools/benchmark.py:20-21` generates `accuracy = random.uniform(0.75, 0.98)` and prints "SUCCESS: Model demonstrates strong adversarial robustness."
- `tools/ultra_benchmark.py` loads the "AI images" from `~/.gemini/antigravity/brain/<uuid>/` on the author's machine. It cannot be reproduced anywhere else.
- Root cause: every loader wraps the dataset download in a bare `except:` and silently pads the dataset with placeholders (`tools/mass_benchmark_sota.py:64-71, 89-97`).
- Probable label inversion: CIFAKE loaded via ImageFolder conventions sorts `FAKE=0, REAL=1`, but the code assumes `1 = AI`. Verify this before any rerun.

### 3.3 P0: The audio/video "real-world validation" uses mislabeled data

`tools/media_benchmark.py`:
- **"Synthetic_Larynx_TTS.wav" (label = AI)** is `kozco.com/tech/piano2.wav`, **a piano recording**. It is not TTS and not speech.
- **"Authentic_Human_Mic.wav" (label = human)** is `LRMonoPhase4.wav`, a stereo channel/phase test file. It is not a natural microphone recording.
- **"Authentic_Camera_Motion.gif" (label = real)** is Wikimedia's *Rotating_earth_(large).gif*, a rendered globe animation. It is not camera footage.
- **"Synthetic_Object_Render.gif" (label = AI)** is that same globe GIF with Gaussian noise added to every 4th frame (`:83-89`). That is a test of "can we detect injected noise", not of AI video.
- The sample size is **n = 2 per modality**.
- Downloads disable TLS verification (`ssl._create_unverified_context()`, lines 42, 56, 70).

The README table marking these as "**Detected**" should be removed.

### 3.4 P0: The model registry contains fabricated performance figures

`models/registry.json` lists, for example, *"Micro-Pattern Breathing Detector … accuracy 0.94, dataset agd-bench-audio-human"* and *"Optical Flow Coherence Engine … highly effective against Sora and Runway Gen-3 … accuracy 0.92"*. There is no breathing analysis anywhere in the code. There is no optical flow (the video module uses a gradient-ratio proxy on 128-px GIF frames). There are no `agd-bench-*` datasets. This file should be emptied, or marked `"status": "planned"` with no metrics.

### 3.5 P1: Text detection is outdated and its heuristics do not separate classes

- **Model age.** `roberta-base-openai-detector` was trained in 2019 on GPT-2 outputs. It is widely documented to fail on modern instruction-tuned LLMs. OpenAI itself withdrew its later, stronger AI-text classifier in 2023 for low accuracy.
- **Mislabelled technique.** "Token-by-Token Perplexity" (`deep_text_forensics.py:72`) computes no perplexity. It runs the same classifier over 50-word chunks, and "Sentence-level RoBERTa" runs it again per sentence. Together these two count as two "independent techniques" with 34% of the ensemble weight.
- **Fallback compression.** When RoBERTa fails to load, both techniques return 0.5. That pins 34% of the ensemble at 0.5, so every text lands near the middle.
- **The heuristics have no discriminative power.** My probe ran the heuristic path:

  | Input | deep-12 score | agd-text score |
  |---|---|---|
  | Repo's own `tests/ai_text.txt` (AI) | 0.451 → "LIKELY HUMAN" | 0.353 |
  | Repo's own `tests/human_text.txt` | 0.368 | 0.139 |
  | Human legal prose (repetitive "The lessee shall…") | 0.483 | **0.466** |
  | AI text with 1-word human edits | 0.434 | 0.354 |
  | Human non-native English | 0.401 | 0.330 |

  The AI sample scores lower than the human legal prose, and every input falls inside a 0.35–0.48 band. Burstiness and TTR heuristics are known to penalize formal, legal, technical and **non-native** writing (Liang et al., 2023, *GPT detectors are biased against non-native English writers*). That is a fairness risk for an Indonesian-built product used on English-as-second-language text.
- **Arbitrary directions.** In `perplexity_proxy` (`deep_text_forensics.py:312`), higher Zipf deviation counts as "more AI", while in `vocabulary_fingerprint` (`:254`) lower deviation counts as "more AI". The same quantity points in opposite directions.
- Text is truncated to 512 *characters* (not tokens) before classification (`agd-text/main.py:82`).
- There is no multilingual support (Bahasa Indonesia included), even though the registry claims "multilingual".

### 3.6 P1: Image heuristics measure format and processing, not generation

- **ELA confound.** ELA measures the error from JPEG re-compression. A PNG (how most generators export) and a camera JPEG differ in ELA *because of the container*, not because of AI. In my probe, the same real photo scored **0.471 as PNG, 0.413 as JPEG q95, 0.392 as JPEG q75, and 0.533 when downscaled 50%**. Re-saving or resizing moves the score more than any realistic AI signal would.
- **Degenerate inputs get confident verdicts.** A **pure white image scores 0.747, "AI-GENERATED"**, and pure black scores 0.666 "AI-GENERATED" (deep-15 engine, which also emits divide-by-zero warnings). Uniform random noise scores "LIKELY REAL".
- **Hand-set thresholds everywhere**, such as `1.0 - global_std / 8.0` and `(ratio - 1.5) / 1.0`, with no fitting on data. The literature finding that GAN images show spectral peaks (Frank et al., 2020) is real, but modern diffusion and autoregressive generators do not reliably show it after resizing and compression.
- **Bug.** `agd-image/main.py:155` reports `raw_freq_ratio` as `freq_score` instead of `freq_ratio`.
- **Analysis resolution.** Images are downsampled to 128×128 or 64×64 before the frequency and SRM analysis, which destroys most of the high-frequency forensic traces.
- There is no localization (where in the image), no inpainting or partial-edit detection, and no face-specific analysis.

### 3.7 P1: Audio heuristics flag noise as AI and cannot read real formats

- **WAV only, and only 8/16-bit.** 24/32-bit WAV, MP3, M4A, OGG and Opus (WhatsApp voice notes are Opus) return a neutral 0.5 with an error.
- **Probe results.** White noise → **0.755 (AI)**; near-silence → **0.749 (AI)**; a pure sine → 0.528. Low feature variance is read as "AI", so any stationary signal (noise, hum, silence) looks synthetic.
- The detector has no speech-specific modelling: no voice-activity detection, no self-supervised speech features (wav2vec2/WavLM), and no anti-spoofing model (AASIST/RawNet). The literature has used these since ASVspoof 2019.
- Python-level loops over frames make long files slow, and there is no duration cap.

### 3.8 P1: Video detection does not handle real video

- The service decodes **GIF only** through PIL. MP4/WebM/MOV, meaning essentially all real video, returns "Could not extract multiple frames".
- It looks at a maximum of 30 frames at 128×128 and ignores the audio track entirely.
- It has no face analysis (FaceForensics++-style), no lip-sync or audio-visual consistency checks, and no generative-video (text-to-video) modelling.
- "High frame-difference CV means deepfake" is not a valid generalization. Scene cuts, camera shake and compression keyframes all trigger it.

### 3.9 P1: The ensemble, "confidence" and calibration are not statistically grounded

- The weights are hand-picked (e.g. 0.18/0.16/0.08…), not learned.
- "Confidence" = `1 - std(technique scores)` (`deep_text_forensics.py:521-522`). That measures *agreement between correlated heuristics*, not the probability of being correct. Ten correlated heuristics that all agree and are all wrong produce "high confidence".
- The 0.5 threshold is not calibrated. Raw scores are not probabilities, yet they are shown to users as "AI Confidence Score: 61.72%".
- Every failure falls back to 0.5 through a bare `except:`. Errors become silent neutral votes, and they are never surfaced.
- The 5-level category bands in `core/main.py:31-36` are a good idea (they include "Inconclusive"), but they only mean something on top of calibrated scores.

### 3.10 P1: Engineering, deployment and security

| Issue | Location | Impact |
|---|---|---|
| `docker-compose.yml` builds `./web`, which does not exist | `docker-compose.yml:44-46` | `docker compose up` fails |
| Module images install only fastapi/uvicorn/pydantic. **numpy, Pillow and transformers are missing** | `modules/*/requirements.txt` | Every module container crashes on import |
| Redis and Celery are declared but unused | `core/requirements.txt`, compose | Dead infrastructure |
| README run command `uvicorn modules.agd-text.main:app` is not importable (a hyphen in a package name) | README Quick Start | Users cannot start modules as documented |
| README runs the text service on port 8001, but its Dockerfile and compose use 8004 (8001 is the image service) | README vs `modules/agd-text/Dockerfile` | Confusing |
| `allow_origins=["*"]` combined with `allow_credentials=True` | `core/main.py:15-21` | Unsafe CORS posture |
| No upload size limit. `await file.read()` loads the whole file into RAM | all `/analyze` endpoints | Trivial memory-exhaustion DoS |
| MIME routing trusts the client-supplied `content_type` | `core/main.py:75` | Easy to spoof. Use magic-byte sniffing |
| TLS verification disabled in downloaders | `tools/media_benchmark.py` | Insecure supply chain |
| Python 3.10 syntax (`float \| None`) while the README says 3.9+ | `core/main.py:26` | Breaks on 3.9 |
| No unit tests, no CI, no linting, no type checking | — | Regressions go unnoticed |
| Committed Office lock file `docs/~$D_Official_Research_Paper.docx` and duplicate DOCX binaries | `docs/` | Repo bloat (~15 MB) |
| Logs committed as UTF-16 with local Windows paths (`C:\Users\X1 CARBON\...`) | `tests/results/*.txt`, `tests/sota_results.txt` | Unreadable, and leaks a local path. `sota_results.txt` is actually a crash trace |
| Model weights are downloaded at first request (lazy load inside the request path) | `agd-text/main.py:29-44` | Cold-start latency and failures happen during a user request |

### 3.11 Claims versus reality

| Claim (README / docs) | Reality |
|---|---|
| "27 independent detection techniques" | 27 hand-tuned, largely correlated heuristics. Two of the "text techniques" are the same 2019 classifier. The deep engines are not exposed by any service |
| "Evaluated on 500+ samples from HC3 and CIFAKE" | The committed results show 100% synthetic placeholder data |
| F1 comparison chart vs GPTZero/ZeroGPT/CIFAKE | AGD's bar is the trivial all-positive F1. The baselines are copied from other papers, measured on other data |
| "Low FPR" | The measured FPR is **100%** in both committed runs |
| Audio/Video "Detected" on real-world streams | A piano labelled as TTS. A noise-injected globe animation labelled as deepfake. n = 2 |
| Registry: breathing detector 94%, optical-flow engine 92% "vs Sora/Runway" | Not implemented. The datasets do not exist |
| "Confidence calibration" | Not implemented. "Confidence" is inverse score dispersion |
| "Adversarial resilience: an evasion that defeats one detector leaves 26 others active" | Untested. Correlated heuristics usually fail together under one transform (re-encode, resize, paraphrase) |

> **Why this matters.** Detection tools are used to make decisions about people: students, journalists, job applicants. Publishing unverified accuracy numbers creates real-world harm and reputational risk. It is also the fastest way to lose credibility with the research community you want to impress. Fixing the claims comes before adding features.

### 3.12 What is genuinely good, and worth keeping

- **The architecture shape.** A gateway plus per-modality microservices is the right decomposition for a multimodal system.
- **Interpretability as a first principle.** Per-signal breakdowns are what auditors need. Keep them, but attach calibrated meaning to each one.
- **An explicit "Inconclusive" band.** This is rare in commercial tools, and it is correct.
- **Readable, self-contained signal-processing code** (MFCC/LFCC from scratch). It is good educational material, and these features remain useful *as inputs to a learned model*.
- **An open-source, MIT-licensed project with a public narrative.** That is a strong base for a community benchmark.

---

## 4. Empirical probe results (reproducible)

Script: run against the repo modules with the transformer disabled, so that only the heuristic path is tested. This matches what happens when model download fails, which in the committed results it did.

| Probe | Expected (ideal detector) | AGD result |
|---|---|---|
| Same real photo: PNG / JPEG95 / JPEG75 / downscaled | Same verdict and similar score | Score moves 0.39 → 0.53 with format and size alone |
| Pure white 256×256 PNG | Inconclusive (no content) | **0.747 "AI-GENERATED"** |
| Pure black 256×256 PNG | Inconclusive | **0.666 "AI-GENERATED"** |
| Uniform random-noise PNG | Inconclusive | 0.426 "LIKELY REAL" |
| AI text from the repo's own test set | High | 0.451 "LIKELY HUMAN" |
| Repetitive human legal prose | Low | 0.483 (higher than the AI text) |
| White-noise WAV | Inconclusive | **0.755** (AI-leaning) |
| Near-silence WAV | Inconclusive | **0.749** (AI-leaning) |
| MP3 bytes | Decoded and analyzed | "Could not decode", score 0.5 |

**Interpretation.** These scores mostly measure *signal stationarity, format and processing history*, not generative origin. That is the classic failure mode of handcrafted forensic heuristics, and it is why the field moved to learned representations, with data alignment that strips out format confounds.

---

## 5. Can an "Artificial General Detector" exist? The theory

### 5.1 Detection is hypothesis testing, and it has a ceiling

Let *H* be the distribution of human/authentic content and *M* the distribution of machine-generated content. For any detector *D*, the best achievable trade-off is bounded by the total variation distance TV(*M*, *H*). Sadasivan et al. (2023) give:

```
AUROC(D)  ≤  1/2 + TV(M,H) − TV(M,H)² / 2
```

As generators improve, TV → 0 and the best possible AUROC → 0.5 (coin-flip). Paraphrasing, re-generation and "humanizer" tools are attacks that push TV toward 0 on purpose. Chakraborty et al. (2023) give the optimistic counterpart: as long as TV > 0, detection becomes possible *with enough samples* (longer text, more frames, more posts by the same account). So **detecting an author or account over many samples is far more feasible than detecting a single short item.**

**Implication for the AGI era.** For a generator that matches the human distribution, passive content-only detection is not possible in principle on single items. An "Artificial General Detector" in the literal sense — any content, any generator, single item, high accuracy — cannot exist against frontier or AGI-level generators. Any product claiming otherwise is overclaiming. A 2026 paper on Russian MGT detection puts it this way: *"origin is a property of the production process, not an observable property of the text."*

### 5.2 Mixed authorship makes "AI vs human" ill-defined

Real content sits on a continuum: human-written; grammar-corrected; translated by AI; outlined by AI and written by a human; AI-drafted and heavily human-edited; fully AI; AI-written then paraphrased by another AI. Images run from a camera photo, to computational photography (every modern phone uses neural processing), to AI denoise or upscaling, to generative fill of one region, to fully synthetic. **A binary label is the wrong output type.** A general detector needs to output *what kind* of AI involvement, *where*, and *how much*, along with uncertainty.

### 5.3 The base-rate problem makes FPR the metric that matters

Suppose a detector has 90% TPR and 1% FPR, and 2% of the inspected content is actually AI:

```
PPV = (0.90 × 0.02) / (0.90 × 0.02 + 0.01 × 0.98) = 0.018 / 0.0278 ≈ 65%
```

One in three "AI" flags is a false accusation, *even at 1% FPR*. At 5% FPR, PPV drops to about 27%. **This is why serious systems report TPR at a fixed low FPR (1%, 0.1%), not accuracy or F1.** It is also why a detector must never be the sole basis for punitive decisions.

### 5.4 Adaptive adversaries

Any published detector becomes a training signal for evasion. Examples: DIPPER and recursive paraphrasing for text; diffusion purification, re-encoding, resizing and re-capture (screenshot, print-and-scan) for images; codec chains and over-the-air re-recording for audio. Watermarks can be stolen, spoofed or scrubbed. A general detector must therefore be built as a **continuously updated service with red-teaming**, not as a static model.

### 5.5 The reframe: from "detect fake" to "establish evidence"

Since passive detection decays toward chance as generators approach AGI quality, the durable strategy flips the burden of proof:

```
                       Strength against frontier/AGI generators
Provenance (signed capture, C2PA)     ████████████  durable — proves "real" cryptographically
Cooperative watermark (SynthID etc.)  ████████      strong if the generator cooperates; removable
Context / behaviour / multi-sample    ███████       strong at account/network level
Cross-modal & semantic consistency    █████         good today; erodes as world models improve
Learned passive forensics             ████          good on known generators; decays on new ones
Handcrafted heuristics (current AGD)  █             weak today; useful only as features/explanations
```

**An "Artificial General Detector" worth building is therefore a *general evidence engine*.** It ingests any content, extracts every available signal — provenance, watermark, forensic, contextual — and produces a calibrated, explainable evidence report with the right uncertainty. Over time it shifts weight from "spot the fake" toward "verify the real".

### 5.6 What "in response to AGI" adds beyond content detection

An AGI-era detector covers more than generated media. It also covers:

| Category | Question | Signals |
|---|---|---|
| **Synthetic content** | Was this made or edited by AI? | Sections 6–7 |
| **Model attribution** | *Which* model or family made it? | Learned attribution heads, watermark keys, model fingerprints, distillation detection |
| **Autonomous agents** | Is this account, session or caller an AI agent? | Interaction timing, browser/automation fingerprints, behavioural biometrics, conversational probes, proof-of-personhood |
| **Synthetic identity** | Is this person real? (KYC, hiring, dating) | Liveness, injection-attack detection, document forensics, cross-source consistency |
| **AI-generated code** | Was this code or commit AI-written? Is it safe? | Code-specific MGT detection, provenance in the IDE/CI, licence/security scanning |
| **Coordinated AI campaigns** | Are many items from one AI-driven operation? | Clustering, near-duplicate semantics, posting-graph analysis |
| **Capability and model provenance** | Is this model a distilled or stolen copy? | Weight and behaviour fingerprinting, watermark radioactivity |

---

## 6. The full detection space: a taxonomy

A "general" detector has to cover the cross-product of **Modality × Manipulation type × Task × Conditions**.

### 6.1 Axis A: modalities (the "every inch" list)

1. **Text**: prose, chat, academic writing, news, reviews, social posts, multilingual (including Bahasa Indonesia and regional languages)
2. **Code**: source, commits, notebooks, smart contracts
3. **Images**: photos, art, illustrations, faces, screenshots, memes, satellite/aerial, medical, scientific figures
4. **Documents**: PDFs, scanned IDs, receipts, invoices, certificates (text + layout + image)
5. **Video**: talking heads, face swap, reenactment, lip-sync, full text-to-video, image-to-video, edited segments
6. **Speech audio**: TTS, voice cloning, voice conversion, partial splicing, phone-channel calls, voice notes
7. **Music and general audio**: AI songs, singing-voice deepfakes, sound effects
8. **3D and spatial**: generated meshes, Gaussian splats, NeRFs, CAD, AR assets
9. **Structured and sensor data**: synthetic tabular data, time series, fake sensor/telemetry, synthetic survey responses
10. **Biometrics**: face/voice/fingerprint presentation and injection attacks
11. **Behavioural / interactive**: AI agents in browsers, chats, calls, games, markets
12. **Composite content**: social posts (image + caption), web pages, news articles with images, video with subtitles

### 6.2 Axis B: manipulation types

| Type | Example | Hard part |
|---|---|---|
| Fully synthetic | Text-to-image, LLM essay, TTS | Generalizing to unseen generators |
| Partial / local edit | Inpainting, generative fill, word substitution, audio splice | **Localization** — most of the content is real |
| Identity manipulation | Face swap, reenactment, voice clone | Needs identity-aware models |
| AI-assisted human | Grammar polish, translation, upscaling, phone night-mode | It is *legitimate*. Must not be flagged as "fake" |
| Human-assisted AI | AI draft with human edits | Partial-authorship estimation |
| Laundering | Paraphrase, re-generation, screenshot, re-record, print-scan | Destroys low-level traces |
| Cheapfakes (non-AI) | Splicing, mis-captioning, slowed video | Not AI, but users expect the system to catch them |
| Real content falsely claimed to be AI ("liar's dividend") | "That real recording is a deepfake" | Needs *positive* authenticity evidence |

### 6.3 Axis C: tasks (output types)

1. **Detection**: P(AI involvement), calibrated, with abstention
2. **Localization**: which pixels, frames, time segments or sentences
3. **Attribution**: model family and version; open vs closed source
4. **Authorship mixture**: the fraction of AI-generated content, and its type (generated, edited, translated)
5. **Provenance verification**: a valid signature, the edit chain, the capture device
6. **Explanation**: human-readable evidence with visual overlays

### 6.4 Axis D: deployment conditions

Compression (JPEG/WebP/AVIF, H.264/H.265/AV1, Opus/AAC), platform transcoding (WhatsApp, Instagram, TikTok, X), resizing and cropping, screenshots and re-capture, low resolution, short duration or length, multiple languages, adversarial post-processing. **A detector that is not evaluated under these conditions is not evaluated.**

### 6.5 Per-modality signal and model map (state of the art, 2023–2026)

| Modality | Provenance / watermark | Learned passive detectors (current direction) | Classical signals (as features) | Key benchmarks |
|---|---|---|---|---|
| **Text** | SynthID-Text (open-sourced in HF Transformers), Kirchenbauer green-list watermarks, watermark-localization methods for mixed text | Zero-shot: **Binoculars**, **Fast-DetectGPT**, DetectGPT. Supervised: fine-tuned encoders and **linear probes on LLM hidden states** (good out-of-domain robustness in 2026 work). Ghostbuster, RADAR (adversarially trained) | Perplexity and its variance (a real LM perplexity, not a proxy), token rank, burstiness, stylometry (as features only) | RAID, M4 / M4GT-Bench, MAGE, DetectRL, HC3 (dated), MULTITuDE (multilingual) |
| **Code** | Watermarking code LLMs (SWEET) | DetectCodeGPT, perturbation and zero-shot methods adapted to code | Naming entropy, comment patterns | CodeMirage-style suites, custom per language |
| **Image** | **C2PA / Content Credentials**, IPTC `DigitalSourceType`, SynthID-Image, Stable Signature, Tree-Ring, `invisible-watermark` | **Frozen foundation-model features + light heads**: UnivFD (CLIP), DINOv2/DINOv3 probes, SigLIP. Pixel-relationship methods (NPR), reconstruction-based (DIRE, AEROBLADE, LaRE²), format-aligned training (B-Free), spectral (SPAI), zero-shot entropy (ZED), test-time adaptation. **Localization**: TruFor, CAT-Net, IML-ViT. **MLLM explainers**: FakeShield, SIDA, LEGION | ELA, JPEG ghosts, DCT, SRM, CFA/demosaicing, PRNU (camera fingerprint, strong proof of *real*), chromatic aberration | GenImage, Chameleon (AIDE), Synthbuster, WildFake, Community Forensics, **WildAIGC-Bench (2026)**, **AIGI-26 (2026)**, DailyBench (2026) |
| **Documents** | C2PA for PDFs, signed PDFs | Document-image AIGI detectors (2026 work shows natural-image detectors fail on documents), layout + OCR consistency models | Font and kerning consistency, metadata, compression history | DocTamper, recent AIGI-document benchmarks |
| **Speech** | **AudioSeal**, SynthID-Audio, C2PA for audio | **SSL front-ends (wav2vec2-XLS-R, WavLM) + AASIST / graph-attention back-ends**, RawNet2. Partial-spoof localization | LFCC/CQCC, phase, breathing and prosody statistics (as features) | ASVspoof 2019/2021/**5**, **In-the-Wild** (Müller 2022), MLAAD, PartialSpoof, SONAR |
| **Music / singing** | SynthID for Lyria, AudioSeal | Spectro-temporal CNN/transformers trained on AI-music corpora | Vocoder harmonics, stem-separation artifacts | SingFake, CtrSVDD, FakeMusicCaps-style sets |
| **Face video** | C2PA video, Video Seal | Frame detectors + temporal models (FTCN, AltFreezing, TALL), LipForensics, **audio-visual sync** models | Blink and head-pose physiology, rPPG (pulse) signals | FaceForensics++, Celeb-DF, DFDC, DeeperForensics, **FakeAVCeleb, LAV-DF, AV-Deepfake1M** |
| **Generative (T2V/I2V) video** | SynthID-Video, Video Seal, C2PA | Unified image+video detectors (2026), reconstruction-based (DIVID), spatio-temporal transformers (DeMamba), explainable artifact detectors (2026) | Physics and temporal-coherence violations, object permanence | GenVideo, GenVidBench, **Deepfake-Eval-2024** (in-the-wild), FakeI2V-Bench (2026), crisis-event video evaluations (2026) |
| **Agents / behaviour** | Agent identity standards, signed agent requests (emerging), proof-of-personhood | Sequence models on interaction telemetry; LLM-probe challenges | Timing entropy, mouse dynamics, automation fingerprints | Mostly proprietary; build your own |

A pattern appears in 2025–2026 research: **frozen vision/audio/language foundation-model features with light probes generalize better to unseen generators** than full fine-tuning or handcrafted features. The new in-the-wild benchmarks still show that most detectors **degrade sharply on real social-media content**. Plan for both facts.

---

## 7. AGD 2.0: reference architecture

### 7.1 System diagram

```
                              ┌──────────────────────────────────────┐
 Upload / URL / API / SDK ───▶│ 0. INGEST & NORMALIZE                │
                              │  magic-byte sniffing, size limits,   │
                              │  ffmpeg/libvips decode, demux        │
                              │  (video→frames+audio+subs+meta;      │
                              │   PDF→text+images+layout; post→      │
                              │   image+caption), SHA-256 + pHash    │
                              └──────────────┬───────────────────────┘
                                             │  normalized "evidence bundle"
             ┌───────────────────────────────┼───────────────────────────────┐
             ▼                               ▼                               ▼
 ┌───────────────────────┐   ┌─────────────────────────────┐   ┌───────────────────────────┐
 │ 1. PROVENANCE         │   │ 2. WATERMARK DETECTORS      │   │ 5. CONTEXT (optional)     │
 │ C2PA manifest verify  │   │ SynthID (text/img/audio/vid)│   │ known-content match,      │
 │ EXIF/XMP/IPTC         │   │ AudioSeal, VideoSeal,       │   │ reverse search, account / │
 │ DigitalSourceType     │   │ Stable Signature, Tree-Ring,│   │ network / agent behaviour │
 │ metadata consistency  │   │ invisible-watermark, LLM WM │   │ multi-sample aggregation  │
 └──────────┬────────────┘   └──────────────┬──────────────┘   └─────────────┬─────────────┘
            │                               │                                │
            │        ┌──────────────────────┴───────────────────────┐        │
            │        ▼                                              ▼        │
            │ ┌──────────────────────────────┐    ┌─────────────────────────┐│
            │ │ 3. PASSIVE FORENSIC EXPERTS  │    │ 4. CROSS-MODAL &        ││
            │ │ (Mixture-of-Experts, routed) │    │    SEMANTIC CONSISTENCY ││
            │ │ text │ code │ image │ doc    │    │ lip-sync, voice↔face,   ││
            │ │ speech │ music │ face-video  │    │ caption↔image, physics, ││
            │ │ gen-video │ 3D               │    │ lighting/shadows,       ││
            │ │ each: detect + localize +    │    │ MLLM explainer (not     ││
            │ │ attribute heads              │    │ judge)                  ││
            │ └──────────────┬───────────────┘    └────────────┬────────────┘│
            │                └──────────────┬──────────────────┘             │
            ▼                               ▼                                ▼
          ┌──────────────────────────────────────────────────────────────────────┐
          │ 6. FUSION & CALIBRATION                                              │
          │  every expert → log-likelihood ratio (LLR), calibrated per domain    │
          │  OOD detector on embeddings → abstain if out-of-distribution         │
          │  hard evidence (valid signature / watermark) handled as strong LLR   │
          │  stacked logistic fusion learned on held-out data; conformal FPR cap │
          └──────────────────────────────────┬───────────────────────────────────┘
                                             ▼
          ┌──────────────────────────────────────────────────────────────────────┐
          │ 7. EVIDENCE REPORT                                                   │
          │  verdict band (5 levels incl. Inconclusive) + calibrated probability │
          │  evidence cards per signal · heatmaps · timeline · attribution       │
          │  limitations & "do not use as sole basis" notice · audit log         │
          └──────────────────────────────────────────────────────────────────────┘
```

### 7.2 Layer details

**Layer 0: Ingest.** Never trust the client MIME type; sniff magic bytes (`python-magic` / `filetype`). Enforce size and duration limits *before* decoding. Use `ffmpeg` for every audio/video codec, `pyvips`/Pillow for images (with decompression-bomb limits), and `pdfplumber`/`pymupdf` for documents. Demux composites so that each part reaches the right expert, and keep the links between parts for cross-modal checks. Hash everything for caching, audit and known-content lookup.

**Layer 1: Provenance.** Verify C2PA manifests with the official `c2pa` SDK (Python bindings available). Report the signer, the claimed generator, the edit actions and signature validity. Read the IPTC `DigitalSourceType` values (`trainedAlgorithmicMedia`, `compositeWithTrainedAlgorithmicMedia`, …). Score metadata *consistency* (camera model vs resolution vs quantization tables) instead of treating missing metadata as evidence, because platforms strip metadata. A **valid signature from a trusted camera or newsroom is the strongest "real" evidence available.**

**Layer 2: Watermarks.** Integrate every detector that is open or available through an API. This layer is near-zero-FPR evidence of AI origin *when present*, but **absence proves nothing**. The report must say so explicitly.

**Layer 3: Passive experts.** One service per modality. Each exposes the same interface and returns detection, localization and attribution heads plus an embedding (used for OOD detection). Section 7.3 covers the model strategy.

**Layer 4: Cross-modal consistency.** These signals are hard for generators to keep consistent across modalities: audio-visual sync (SyncNet-style), speaker identity versus face identity, caption-image agreement (CLIP similarity, used carefully), lighting, shadow and reflection geometry, temporal object permanence. Use a multimodal LLM to **generate the explanation** and propose hypotheses, but **never as the scorer**: MLLMs hallucinate artifacts, and their judgments are poorly calibrated.

**Layer 5: Context (platform tier).** Multi-sample aggregation (Section 5.1: more samples break the ceiling), account history, posting cadence, coordination graphs, and agent-behaviour signals. This is where "detecting AGI-driven activity" is actually feasible.

**Layer 6: Fusion and calibration.**
- Each expert outputs a score. Map it to a **log-likelihood ratio** with calibration fitted on held-out data, per domain (platform/codec/language): Platt, isotonic, or temperature scaling.
- Fuse with a stacked logistic regression learned on held-out data, accounting for correlation between experts. Do not hand-pick weights.
- Run an **OOD detector** (e.g. Mahalanobis distance or kNN distance in the embedding space). If the input is unlike anything the system was calibrated on, **abstain** ("Inconclusive — unfamiliar content type").
- Use **conformal prediction** to guarantee the FPR at the operating point (e.g. ≤1% on the calibration distribution).
- Handle provenance and watermark hits as near-deterministic evidence with their own known error rates.

**Layer 7: Report.** Return a stable JSON schema plus a human view:

```json
{
  "job_id": "…",
  "content": {"sha256": "…", "type": "video/mp4", "duration_s": 42.1, "parts": ["video", "audio", "metadata"]},
  "verdict": {
    "band": "LIKELY_AI_INVOLVED",
    "p_ai_involvement": 0.87,
    "interval_90": [0.78, 0.93],
    "abstained": false,
    "operating_point": "FPR<=1% (calibration set: social-video-v3)"
  },
  "evidence": [
    {"layer": "provenance", "signal": "c2pa", "result": "absent", "llr": 0.0,
     "note": "No manifest. Absence is not evidence (platforms strip metadata)."},
    {"layer": "watermark", "signal": "videoseal", "result": "not_detected", "llr": 0.0},
    {"layer": "forensic", "expert": "face-video-v2", "llr": 2.1, "segments": [[12.0, 19.5]],
     "explanation": "Mouth-region temporal artifacts in 12.0–19.5s"},
    {"layer": "cross_modal", "signal": "av_sync", "llr": 1.4, "segments": [[12.3, 18.9]],
     "explanation": "Lip motion lags audio by ~180 ms only in this span"}
  ],
  "attribution": {"family": "lip-sync class", "confidence": "low"},
  "limitations": ["Heavy recompression detected (quality ~0.4)", "Non-English speech: lower calibration coverage"],
  "model_versions": {"face-video": "2.3.1", "fusion": "2026.11.2"},
  "disclaimer": "Probabilistic evidence for human review; not proof of origin."
}
```

### 7.3 Model strategy: "a model for every inch" without 100 separate models

Do **not** train one giant end-to-end model, and do **not** train hundreds of narrow ones. Use **a few shared foundation backbones with many light heads**:

| Backbone (frozen or LoRA) | Heads trained on top | Why |
|---|---|---|
| **Open LLM** (a 1–8B instruction-tuned model, plus a paired base model) | Binoculars-style zero-shot score, linear probe on hidden states (detection), token-level tagger (localization / mixed authorship), attribution classifier, code head | Zero-shot methods need no training data for new generators. Probes on hidden states are robust out-of-domain |
| **Vision foundation model** (CLIP/SigLIP-2/DINOv3 ViT) + a small low-level residual branch (NPR/SRM-style) | Image detection, patch-level localization map, attribution, document-image head | Semantic features generalize across generators. The residual branch catches low-level traces when present |
| **Speech SSL model** (wav2vec2-XLS-R / WavLM) | AASIST-style anti-spoof head, frame-level partial-spoof localization, speaker-consistency embedding, music/singing head | The established top approach on ASVspoof5 and In-the-Wild-type data |
| **Video**: the vision backbone per frame + a temporal transformer, and an AV-sync model | Face-swap/reenactment head, generative-video head, temporal localization | Reuses the image backbone. Temporal modelling catches flicker and physics errors |
| **Multimodal LLM** (open-weight VLM) | Explanation generation, semantic-anomaly hypotheses, OCR/document reasoning | Turns evidence into language. It is *not* the decision-maker |

**Routing.** The ingest layer routes each part to the right heads (a Mixture-of-Experts at system level, not inside the network). Adding coverage for a new generator then means training or refreshing a head, which takes hours, instead of retraining a backbone.

**Training data: what matters most.**
1. **A generator zoo, refreshed continuously.** Generate with every major open model (and API models where the terms of service allow), across prompts, styles, resolutions and languages. Record generator metadata for attribution.
2. **Authentic data at scale and with diversity**: many camera brands and phones, microphones, recording rooms, writing genres, **Indonesian and other languages**, non-native writers, accents, skin tones.
3. **Format and processing alignment.** Real and fake must share the same distributions of resolution, JPEG/WebP quality, codec and resize history. Otherwise the model learns "PNG = AI" — the exact confound behind AGD's ELA (see B-Free and other 2025–2026 data-alignment results).
4. **Augmentation that mimics platforms**: chains such as WhatsApp → screenshot → Instagram, Opus phone codecs, re-recording, print-scan.
5. **Hard negatives**: human content that fools current detectors (formal writing, ESL writing, heavily edited photos, computational photography, studio voice-overs).
6. **Partial manipulations** with pixel, frame or token masks, for the localization heads.

**Continual "generator-drift" loop.**
```
new generator released → auto-generate eval set (48h) → measure TPR@1%FPR per head
  → if degraded: add to training zoo → retrain heads → recalibrate → shadow deploy
  → A/B on held-out wild data → promote → registry updated with REAL metrics
```

### 7.4 Engineering stack (practical)

- **Serving.** The FastAPI gateway stays. Put models behind Triton or vLLM (LLM backbone) or TorchServe. Run a GPU worker pool with a job queue (the Redis/Celery already in the stack, or RQ/Arq). Load models at startup, never inside a request.
- **Async jobs** for video and large files: `POST /v2/jobs` → `job_id` → poll or webhook.
- **Model registry**: MLflow or a simple signed manifest, with **measured metrics, dataset hashes and a link to the evaluation report** for every version.
- **Storage and privacy**: content-addressed storage with a TTL (delete uploads after N hours by default), no training on user uploads without opt-in, and encryption at rest.
- **Observability**: per-expert latency, score drift, abstention rate, and the proportion of results in "Inconclusive".
- **SDKs and integrations**: Python/JS SDKs, a browser extension that shows C2PA plus a verdict, a CMS plugin for newsrooms, a messaging-app bot (WhatsApp/Telegram are major misinformation channels in Indonesia).

---

## 8. Evaluation protocol (non-negotiable)

1. **Splits that measure generalization.** Leave-one-generator-out; cross-dataset; train on one era of generators and test on a later one; held-out languages and platforms.
2. **In-the-wild sets**: Deepfake-Eval-2024, WildAIGC-Bench, In-the-Wild audio, and your own collection of real viral content with verified labels.
3. **Robustness suite**: JPEG/WebP quality 30–95, resizing 0.25–2×, crops, screenshots, platform transcodes, codec chains, noise, and text paraphrasing (DIPPER, recursive), translation round-trips, and light human edits.
4. **Adaptive adversary**: a red team with white-box and black-box access attempts evasion. Report the cost of evasion, not just accuracy.
5. **Fairness slices**: native vs non-native writers, Bahasa Indonesia vs English, genres, accents, skin-tone groups, device classes. Report the FPR per slice.
6. **Metrics**: AUROC; **TPR at 1% and 0.1% FPR**; ECE and Brier score (calibration); abstention rate and accuracy on non-abstained items; localization IoU/F1; attribution top-1/top-5; latency and cost per item. Always report **95% confidence intervals** (bootstrap).
7. **Discipline**: freeze thresholds before looking at the test set. Never tune on the test set (the current `build_final_report.py` does exactly this). Publish the evaluation code, the dataset manifests and their hashes. **Make loaders fail loudly** if data is missing.
8. **Baselines measured on your data**: run open baselines (Binoculars, Fast-DetectGPT, UnivFD, NPR, AASIST, etc.) on *the same* test sets. Never put externally reported numbers in the same chart as your own.

---

## 9. Roadmap

### Phase 0: Honesty and hygiene (1–2 weeks)
- [ ] `core/main.py`: call the modules through `httpx.AsyncClient` with timeouts. Remove `random`.
- [ ] README: replace the benchmark section with "Under re-evaluation". Remove the media "Detected" table. Fix the claims in Section 3.11.
- [ ] `models/registry.json`: mark everything as `planned`, with no metrics.
- [ ] Delete `tools/benchmark.py` (random output), or turn it into the real harness.
- [ ] Remove the silent dataset fallbacks and the test-set threshold search.
- [ ] Fix compose (remove `web` or add it), the module requirements, ports, and the Quick Start command.
- [ ] Security: upload size limits, magic-byte sniffing, CORS allow-list, TLS verification back on.
- [ ] Add `pytest` unit tests for every endpoint and a regression test set; GitHub Actions CI (lint, type-check, tests).
- [ ] Clean the repo: Office lock files, UTF-16 logs, duplicate DOCX files (move generated reports to Releases).

### Phase 1: Real baselines and the evaluation harness (weeks 3–8)
- [ ] `agd-eval`: dataset manifests (RAID, M4GT, GenImage/Chameleon, ASVspoof5/In-the-Wild, FakeAVCeleb), standard metrics, CI-reproducible reports.
- [ ] Text v2: Binoculars + Fast-DetectGPT zero-shot, plus a linear probe on an open LLM. Multilingual including Indonesian.
- [ ] Image v2: frozen CLIP/DINOv3 probe trained on format-aligned data, plus an NPR-style residual branch.
- [ ] Audio v2: ffmpeg decoding, VAD, wav2vec2-XLS-R + AASIST head.
- [ ] Provenance v1: C2PA verification, IPTC/EXIF, SynthID-Text detector, AudioSeal, open image watermark detectors.
- [ ] Calibration (temperature/isotonic) and a real 5-band output. Keep the heuristics as *features and explanations* only.

### Phase 2: Video, cross-modal, localization, fusion (months 3–4)
- [ ] Video v2: MP4/WebM via ffmpeg, face pipeline, temporal model, generative-video head, AV-sync.
- [ ] Localization heads (image masks, audio/video time segments, sentence-level text tagging).
- [ ] Learned fusion, OOD abstention, conformal FPR control.
- [ ] Evidence-report UI (the missing `web/`), with heatmaps and a timeline.

### Phase 3: Breadth and durability (months 5–9)
- [ ] Attribution heads (model family). Mixed-authorship estimation for text.
- [ ] Documents (IDs, receipts, PDFs), code, music/singing.
- [ ] Generator-drift pipeline (Section 7.3) with automated re-evaluation within 48h of major releases.
- [ ] Red-team program and a public leaderboard (an "AGD-Bench" that is real this time, including Indonesian data).

### Phase 4: AGI-era posture (month 9+)
- [ ] Shift the product emphasis to **verify-the-real**: C2PA signing for creators and newsrooms, a capture-app SDK.
- [ ] Platform tier: multi-sample account analysis, coordinated-campaign detection, agent-behaviour detection API.
- [ ] Standards participation (C2PA, content-provenance working groups), and partnerships with generator vendors for watermark-detection access.

---

## 10. Ethics, legal and product positioning

- **Never the sole basis for decisions** about people (academic misconduct, hiring, moderation bans). Put this in the API response, the UI and the Terms of Service.
- **Publish error rates per demographic and language slice.** The text-detection bias against non-native writers is documented, and it matters for an Indonesian product.
- **Privacy.** Uploaded content can be sensitive (faces, voices, IDs). Use data minimization, a short retention TTL, and opt-in training only. Comply with **Indonesia's Personal Data Protection Law (UU PDP No. 27/2022)** and GDPR for EU users.
- **Regulatory tailwinds.** The **EU AI Act Article 50** requires machine-readable marking of AI-generated content and deepfake disclosure (obligations applying from August 2026). China's AI-content labelling measures took effect in September 2025, and other jurisdictions are following. Provenance and watermark *detection* is therefore becoming compliance infrastructure. That is a stronger market position than "AI or not" scoring.
- **Positioning.** Present AGD as an *open, explainable evidence engine for AI-content provenance*. It is a credible, defensible niche against closed black-box detectors, and it matches what the README's design principles already promise.

---

## 11. Concrete code-level fix list

| File:line | Fix |
|---|---|
| `core/main.py:6, 49, 81` | Remove `random`. Forward the request to `http://agd-<modality>:<port>/analyze` with `httpx.AsyncClient(timeout=…)`. Propagate module errors as HTTP 502 |
| `core/main.py:15-21` | Read the CORS origins from env. Drop `allow_credentials` or use explicit origins |
| `core/main.py:70-75` | Sniff magic bytes. Reject over `MAX_UPLOAD_MB` *while streaming* |
| `modules/*/requirements.txt` | Add `numpy`, `Pillow`, and for text `transformers` + `torch`. Pin the versions |
| `modules/agd-text/main.py:29-44` | Load the model at startup (FastAPI lifespan). Report `degraded` in `/health` instead of silently returning -1 |
| `modules/agd-text/main.py:82` | Truncate by tokens through the tokenizer, not by `text[:512]` characters |
| `modules/agd-image/main.py:155` | `raw_freq_ratio` should report `freq_ratio`, not `freq_score` |
| `modules/agd-image/main.py:47, 82` | Do not downsample to 128 px before forensic analysis. Use native resolution or tiled crops |
| `modules/agd-audio/main.py:189-213` | Replace the `wave` + `struct` loader with ffmpeg/`soundfile` decoding and resampling to 16 kHz |
| `modules/agd-video/main.py:453-473` | Use PyAV/ffmpeg for MP4/WebM. Sample frames uniformly in time. Extract audio |
| `modules/deep_*_forensics.py` (all `except:`) | Catch specific exceptions. Record `{"status": "error", "reason": …}` and **exclude** failed signals from fusion instead of inserting 0.5 |
| `modules/deep_text_forensics.py:72` | Rename "token_perplexity" to "chunked_classifier", or implement real LM perplexity |
| `modules/deep_*:516-524 / 650-660` | Replace the hand weights with a fitted logistic stacker. Replace "confidence = 1 − std" with calibrated probabilities |
| `tools/mass_benchmark*.py` | Remove the synthetic fallback. `raise` if the dataset fails to load. Verify label semantics |
| `tools/build_final_report.py:31-50` | Delete the test-set threshold/direction search |
| `tools/media_benchmark.py` | Delete or rebuild with real labelled TTS/human speech (ASVspoof5 / In-the-Wild) and real deepfake video. Re-enable TLS verification |
| `tools/benchmark.py` | Delete (it prints random accuracies) |
| `tools/ultra_benchmark.py:62` | Remove the dependency on `~/.gemini/antigravity/...`. Use a versioned dataset manifest |
| `docker-compose.yml:44-51` | Remove the `web` service until it exists. Add healthchecks. Remove Redis until it is used |
| `docs/~$D_Official_Research_Paper.docx`, `tests/results/*.txt` | Delete. Add `~$*` to `.gitignore`. Write logs as UTF-8 |

---

## 12. Appendix

### 12.1 How the metrics in §3.2 were recomputed

```bash
python3 - <<'EOF'
import csv
from collections import defaultdict
def auc(y, s):
    pos = [b for a, b in zip(y, s) if a == 1]; neg = [b for a, b in zip(y, s) if a == 0]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
g = defaultdict(list)
for r in csv.DictReader(open("docs/reports/benchmark_results_sota.csv")):
    g[r["type"]].append((int(r["label"]), float(r["score"])))
for t, rows in g.items():
    y, s = zip(*rows)
    fp = sum(1 for a, b in rows if a == 0 and b > 0.5); tn = sum(1 for a, b in rows if a == 0 and b <= 0.5)
    print(t, "n=", len(rows), "distinct scores=", len(set(s)), "AUROC=", round(auc(y, s), 3), "FPR=", fp / (fp + tn))
EOF
```
Output: `text n=300 distinct scores=1 AUROC=0.5 FPR=1.0` and `image n=200 distinct scores=24 AUROC=0.449 FPR=1.0`.

### 12.2 Key references

**Theory and limits**
- Sadasivan et al. (2023). *Can AI-Generated Text be Reliably Detected?* (TV-distance AUROC bound; paraphrase attacks)
- Chakraborty et al. (2023). *On the Possibilities of AI-Generated Text Detection.* (sample-complexity view)
- Liang et al. (2023). *GPT Detectors Are Biased Against Non-Native English Writers.* Patterns.
- *Robust Detection of LLM-Generated Text under Contamination* (2026, arXiv 2609.29935)
- *Same Origin, Different Verdicts: Text Production Conditions Confound MGT Detection in Russian* (2026, arXiv 2611.05385)

**Text**
- Mitchell et al. (2023) DetectGPT · Bao et al. (2024) Fast-DetectGPT · Hans et al. (2024) Binoculars · Verma et al. (2024) Ghostbuster · Hu et al. (2023) RADAR
- Dugan et al. (2024) RAID benchmark · Wang et al. M4 / M4GT-Bench · Li et al. MAGE
- Kirchenbauer et al. (2023) *A Watermark for LLMs* · Dathathri et al. (2024) SynthID-Text, Nature
- *Linear Probing Provides Robust and Efficient Detection of MGT* (2026, arXiv 2608.24780)
- *Optimal Watermark Localization in Mixed-Source LLM Texts* (2026, arXiv 2608.14906)

**Image**
- Wang et al. (2020) *CNN-generated images are surprisingly easy to spot… for now* · Frank et al. (2020) frequency analysis
- Ojha et al. (2023) UnivFD (CLIP features) · Tan et al. (2024) NPR · Wang et al. (2023) DIRE · Ricker et al. (2024) AEROBLADE · Cozzolino et al. B-Free (2025), ZED (2024)
- Guillaro et al. (2023) TruFor (localization) · Xu et al. FakeShield (MLLM explainability)
- Zhu et al. (2023) GenImage · Yan et al. (2024) Chameleon/AIDE
- *WildAIGC-Bench* (2026, arXiv 2610.28087) · *AIGI-26* (2026, arXiv 2611.30236) · *DailyBench* (2026, arXiv 2607.24016)
- *Anchor-Regularized Adaptation … with DINOv3* (2026, arXiv 2608.15196) · *Intermediate Representations are Strong AIGI Detectors* (2026, arXiv 2605.04358)
- *Beyond Natural Images: AIGI Detection in Documents* (2026, arXiv 2609.14352)
- Fernandez et al. (2023) Stable Signature · Wen et al. (2023) Tree-Ring watermarks

**Audio**
- Jung et al. (2022) AASIST · Tak et al. (2022) wav2vec2 + AASIST · ASVspoof 2019/2021/5 · Müller et al. (2022) *Does Audio Deepfake Detection Generalize?* (In-the-Wild) · San Roman et al. (2024) AudioSeal

**Video**
- Rössler et al. (2019) FaceForensics++ · Haliassos et al. (2021) LipForensics · Khalid et al. (2021) FakeAVCeleb · Cai et al. AV-Deepfake1M
- Chandra et al. (2025) Deepfake-Eval-2024 · Chen et al. (2024) DeMamba/GenVideo · Liu et al. (2024) DIVID
- *Video as Natural Augmentation: Unified AIGI and Video Detection* (2026, arXiv 2605.21977) · *Verus-Insight* (2026, arXiv 2610.30866) · *FakeI2V-Bench* (2026, arXiv 2608.03096) · *AI-Generated Video Attacks on Real-World Crisis Events* (2026, arXiv 2608.14391)

**Provenance and policy**
- C2PA Technical Specification 2.x · IPTC Digital Source Type vocabulary · EU AI Act Article 50 · Indonesia UU PDP No. 27/2022

---

*Prepared as an independent technical audit. All findings reference the code at commit `284a790` and can be reproduced with the commands in §12.1 and the probe described in §4.*
