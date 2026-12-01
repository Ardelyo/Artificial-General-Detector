# Unified / Multimodal "General" AI-Content Detectors, MLLM Explainable Detection, and Deployed Industry Systems (2025–2026)

Research date: 2026-12-01. Scope: academic unified/MLLM detectors, reasoning/RL detectors, fusion/MoE, cross-modal consistency, industry systems, deployment lessons, continual learning, and what a "breakthrough architecture" looks like. Vendor claims are labelled **[VENDOR CLAIM]**; independent measurements are labelled **[INDEPENDENT]**; author self-reported academic results are labelled **[SELF-REPORTED]**. Many 2026 arXiv items were seen only at abstract level (noted per item).

---

## 1. Academic unified detectors and MLLM-based explainable detection (FakeShield, SIDA, LEGION, So-Fake, LOKI, etc. and 2025–2026 successors)

### Takeaway
A "truly unified" detector covering text + image + video + audio + documents with one backbone does not exist in published form as of late 2026. The closest are MLLM-based models covering image + video (BusterX++), image + video + text (IVT-Guard, Sept 2026), and image forgery across natural/document/face domains (Venus-DeFakerOne, Ant Group). Audio is consistently absent from MLLM unified detectors, and all headline numbers are self-reported on authors' own benchmarks.

### Cited Findings
- Lineage of MLLM explainable detectors (each a backbone that classifies + localizes + explains): SIDA (Dec 2024, social-media image deepfake detection, localization and explanation with a large multimodal model) — [arXiv 2412.04292](https://www.alphaxiv.org/abs/2412.04292); LEGION (Mar 2025, "learning to ground and explain" for synthetic image detection) — [arXiv 2503.15264](https://www.alphaxiv.org/abs/2503.15264); So-Fake (May 2025, social-media forgery benchmark + explanation) — [arXiv 2505.18660](https://www.alphaxiv.org/abs/2505.18660).
- **IVT-Guard (Xiamen Univ. + Tencent YouTu, Sept 2026)**: billed as an "All-in-One Reasoning Model" for AIGC detection across **image, video and text** on an MLLM backbone. Three-stage training: (1) artifact-aware pre-training, (2) artifact-to-evidence SFT with artifact-aware injection, (3) "Evidence-Verdict Consistency" GRPO. Dataset IVT-Set: >152K image/video/text samples with multi-granularity CoT trajectories. Claims SOTA in-domain, out-of-domain and cross-dataset, with no metrics in the abstract **[SELF-REPORTED, abstract only]**. The staged design is framed as avoiding the trade-off where explicit reasoning supervision hurts detection accuracy — [arXiv 2609.33585](https://arxiv.org/abs/2609.33585)
- **BusterX++ (Univ. of Liverpool, Jul 2025)**: unified MLLM for joint **image + video** AIGC detection and explanation. Uses a *single-stage pure RL* strategy driven by sparse outcome rewards; reports that pure RL beats an SFT+RL baseline in the unified setting and keeps higher policy entropy (more exploration). New benchmark GenBuster-Bench++ (balanced image/video, recent generators, human-difficulty screening) **[SELF-REPORTED]** — [arXiv 2507.14632](https://arxiv.org/abs/2507.14632)
- **Venus-DeFakerOne (Ant Group, May 2026)**: "Unified Fake Image Detection & Localization," which explicitly targets the collapsing boundary between document editing, natural-image manipulation and face forgery (abstract seen only) — [arXiv 2605.14091](https://www.alphaxiv.org/abs/2605.14091)
- **Omni-Fake (May 2026)**: benchmark for *unified multimodal* social-media deepfake detection, motivated by existing benchmarks being "constrained by their single-modality scope" — [arXiv 2605.01638](https://www.alphaxiv.org/abs/2605.01638)
- Other 2026 MLLM explainable image detectors: FakeVLM-R1 ("internalizing physical laws via CoT," May 2026) — [arXiv 2605.30062](https://www.alphaxiv.org/abs/2605.30062); ReAlign (reasoning-aligned representation, May 2026) — [arXiv 2605.16080](https://www.alphaxiv.org/abs/2605.16080); human-centric grounding (Fudan + NVIDIA, Aug 2026) — [arXiv 2608.01988](https://www.alphaxiv.org/abs/2608.01988); Deep Residual Injection, which feeds low-level forensic signals into an MLLM because "semantic-level inconsistencies" are disappearing in realistic AIGI (Jun 2026) — [arXiv 2606.15880](https://www.alphaxiv.org/abs/2606.15880).
- Image-text manipulation (DGM4) with evidence-grounded forensic reasoning (CASIA, Aug 2026) — [arXiv 2608.08009](https://www.alphaxiv.org/abs/2608.08009).
- A 2026 paper reports that a **linear probe on frozen DINOv3 features can outperform specialized AIGI detectors in the wild**, which motivates adapting foundation vision backbones rather than training detectors from scratch — [arXiv 2608.04935](https://www.alphaxiv.org/abs/2608.04935)

**Calibration, robustness and hallucination of MLLM detectors**
- **Defake-o3 (SJTU + Ant Group, Aug 2026)** states directly that MLLM detector explanations are often *speculative*: they cite vague or hallucinated artifacts, miss subtle localized flaws from the newest generators, and give evidence humans cannot check. Its fix is iterative zoom-in on suspicious regions plus an **Evidence Verifier trained on human verification annotations** that provides RL rewards favouring grounded evidence and penalizing unsupported claims. It releases GroundFake (bounding-box evidence, human-verified reasoning) and FakeFrontier (OOD benchmark, 10 recent generators). Gains are claimed with no numbers in the abstract **[SELF-REPORTED]** — [arXiv 2608.16259](https://arxiv.org/abs/2608.16259)
- "Not Every Cue Is Evidence" (Oct 2026) argues that training cues derived from the forgery-generation process are often *not supported by the input image*, so distilling them yields unfaithful explanations — [arXiv 2610.16452](https://www.alphaxiv.org/abs/2610.16452)
- **Typographic attack** (Yonsei, Sept 2026): VLM-based AIGI detectors can be manipulated by text rendered inside the image, because they read text — [arXiv 2609.39662](https://www.alphaxiv.org/abs/2609.39662)
- "Can VLMs reason about AI edits in images?" (RPI + IBM, Jul 2026) examines VLM ability to localize and explain AI-tampering — [arXiv 2607.28464](https://www.alphaxiv.org/abs/2607.28464)
- **[INDEPENDENT]** Purdue "Fit for Purpose?" study on real political deepfakes (232 images, 173 videos, heavily fake-skewed) found general-purpose LVLMs had **high false-acceptance rates (FAR)** even when AUC was decent. GPT-5: image ACC 84.55 / AUC 96.63 / FAR 18.00; video 68.79 / 85.28 / 36.88. Claude-Sonnet-4.5: image 87.50 / 93.01 / 14.00; video 73.99 / 80.04 / 27.66. Gemini-2.5-pro: image 88.79 / AUC 65.48 / FAR 6.50. Open LLaVA-1.5 models had AUC ≈ 27–56 (near or below chance). Most LVLMs were reportedly robust to post-processing — [arXiv 2510.16556](https://arxiv.org/html/2510.16556v2)

### Inferences
- The "unified" frontier in 2026 is MLLM backbones extended to image + video (+ text). No paper unifies audio, documents and composite media with explainable evidence in one model, which is the main white-space for an "Artificial General Detector."
- The field's own 2026 papers concede that MLLM rationales hallucinate. The response has been to make evidence *verifiable* (zoom-in, bounding boxes, verifier rewards) rather than just fluent.
- High AUC with high FAR or miscalibrated thresholds is a recurring pattern for VLM detectors, so threshold calibration is a separate engineering problem from ranking quality.

### Gaps
- Not retrieved this session: primary details and numbers for **FakeShield, AntifakePrompt, FakeBench, LOKI**. From prior knowledge (not re-verified here), the likely IDs are FakeShield arXiv 2410.02761, AntifakePrompt arXiv 2310.17419, FakeBench arXiv 2404.13306, and LOKI arXiv 2410.09732 (a multimodal synthetic-data detection benchmark covering video, image, 3D, text and audio). The writer should verify these before citing.
- No numeric results were available for IVT-Guard, Defake-o3 or Venus-DeFakerOne, because only abstracts were read.
- No published Expected Calibration Error (ECE) comparisons of MLLM detectors were found.

---

## 2. Reasoning and RL-trained ("thinking") detectors (GRPO forensic reasoners) — do they generalize better?

### Takeaway
GRPO and RL fine-tuning became the default recipe for MLLM forensic detectors in 2025–2026. Authors consistently report better OOD generalization and better explanation quality than SFT alone, and BusterX++ reports pure RL beating SFT+RL. All of this evidence is self-reported. In-the-wild audits have not yet tested RL-trained reasoners specifically.

### Cited Findings
- ThinkFake (NTU / Academia Sinica / Microsoft, Sept 2025): reasoning MLLM for AIGI detection — [arXiv 2509.19841](https://www.alphaxiv.org/abs/2509.19841)
- BusterX++: pure outcome-reward RL beats SFT+RL for unified image/video. The authors attribute the gain to higher entropy and exploration **[SELF-REPORTED]** — [arXiv 2507.14632](https://arxiv.org/abs/2507.14632)
- IVT-Guard: an "Evidence-Verdict Consistency GRPO" stage that rewards agreement between the cited evidence and the final verdict **[SELF-REPORTED]** — [arXiv 2609.33585](https://arxiv.org/abs/2609.33585)
- Defake-o3: RL with a learned **evidence-verifier reward**, explicitly targeting hallucinated rationales — [arXiv 2608.16259](https://arxiv.org/abs/2608.16259)
- Metric-Aligned GRPO for explainable deepfake detection (Univ. Ljubljana, Nov 2026): aligns the RL reward with evaluation metrics for joint classification and explanation — [arXiv 2611.14436](https://www.alphaxiv.org/abs/2611.14436)
- SPARED (Aug 2026): a reasoning detector trained on *adversarially edited* data to break three dataset failure modes. The listed issue is that real and fake training images differ in confounded ways — [arXiv 2608.12876](https://www.alphaxiv.org/abs/2608.12876)
- **Agentic tool-use detectors**: FACT (forensic agent with compiled tool-use trajectories, Sept 2026), motivated by open-world generators against which fixed detectors fail — [arXiv 2609.05876](https://www.alphaxiv.org/abs/2609.05876); Agentic Tool-Augmented Reasoning for explainable forgery detection (NTU + Ant Group, Sept 2026) — [arXiv 2609.39066](https://www.alphaxiv.org/abs/2609.39066); Antiphony, a dual-process agent for video deepfakes with **real-video calibration** to limit false alarms on authentic footage (NTU, Nov 2026) — [arXiv 2611.29999](https://www.alphaxiv.org/abs/2611.29999)

### Inferences
- The 2026 trend runs from "MLLM explains" (2024–25) to "RL-trained reasoner with verifiable evidence" (2025–26) to "agent that calls forensic tools (frequency analysis, noise, metadata, specialist detectors) and reasons over their outputs" (late 2026). The agentic pattern maps closely onto a general detector, with the MLLM acting as an orchestrator rather than as the sole detector.
- Whether RL reasoning improves *in-the-wild* generalization (as on Deepfake-Eval-2024) remains unproven, because none of these papers report results on independent in-the-wild sets in their abstracts.

### Gaps
- No independent head-to-head of RL reasoners against classic detectors on Deepfake-Eval-2024 or similar was found.
- Inference cost and latency of thinking detectors at platform scale were not reported in the material read.

---

## 3. Mixture-of-experts and fusion: combining detectors, calibration, abstention, OOD

### Takeaway
Industry systems are ensembles in practice (Reality Defender says so explicitly). The academic MoE work in 2026 is mostly within-modality (speech MoE, audio-visual sparse MoE, forensic-semantic MoE for inpainting). Principled calibration and abstention across experts is rarely addressed. Benchmarks show threshold miscalibration and class imbalance distort reported accuracy.

### Cited Findings
- **Reality Defender [VENDOR CLAIM]**: an "ensemble of models" adopted after its founders found that one detector could not keep up with generation methods. Per-modality detectors run concurrently (audio spectrogram artifacts, image noise/texture, video temporal instability), and "ensemble fusion" combines the outputs. The company claims "thousands of different approaches" per scan; the fusion method is unpublished. It argues for one architecture scoring every channel and correlating results, rather than siloed tools. Runs on NVIDIA Dynamo-Triton — [Reality Defender: multiple detection models](https://www.realitydefender.com/blog/multiple-detection-models); [kitchen-sink approach](https://www.realitydefender.com/insights/a-kitchen-sink-approach-to-deepfake-detection); [single-channel gap](https://www.realitydefender.com/insights/why-single-channel-deepfake-detection-leaves-a-gap)
- DF-MoE (Bucharest / TUM / Tübingen, Aug 2026): multimodal sparse MoE for audio-visual deepfakes, conjecturing that overfitting to generation methods limits generalization — [arXiv 2608.23363](https://www.alphaxiv.org/abs/2608.23363)
- FUSED (Univ. of Amsterdam, Aug 2026): forensic-semantic MoE for inpainting detection and localization. Its premise is that global-artifact detectors miss local edits and that artifacts vary across generators — [arXiv 2608.28302](https://www.alphaxiv.org/abs/2608.28302)
- Domain-adaptive dual-gating MoE for speech deepfakes (PolyU, Sept 2026) — [arXiv 2609.33709](https://www.alphaxiv.org/abs/2609.33709)
- LOGER: a local–global ensemble for in-the-wild deepfake detection (2026) — [arXiv 2604.03558](https://arxiv.org/pdf/2604.03558)
- **VendorBench-100 [INDEPENDENT-ish academic benchmark]**: 36 models across commercial APIs, zero-shot VLMs and open-source detectors, tested on 100 adversarial edge-case images in 8 families (face swaps, T2V stills, AI photo edits, avatar compositing, unknown provenance, compressed frames). Commercial APIs have the best median performance, though some open-source models compete with the best LLMs. **A subset of strong rankers is miscalibrated at its default threshold**, so high ROC-AUC overstates usefulness. Accuracy and F1 are unreliable under class imbalance; the authors recommend reporting MCC and specificity. v2 corrected a scoring error for Neural Defend and TruthScan and softened the claim, finding MCC and AUC correlate (r ≈ 0.86) — [arXiv 2607.06254](https://arxiv.org/abs/2607.06254)
- Antiphony uses calibration against *real* videos to limit false alarms, which is an abstention-adjacent design — [arXiv 2611.29999](https://www.alphaxiv.org/abs/2611.29999)

### Inferences
- A general detector would likely be an MoE or ensemble of modality- and artifact-specialist experts plus a calibrated meta-learner. The missing pieces in the literature are (a) per-expert calibration to a common probability scale, (b) explicit abstention and "unknown generator" outputs, and (c) evaluation with MCC, specificity and FPR at fixed operating points rather than accuracy.

### Gaps
- No vendor publishes fusion or calibration methods. No academic paper found presents a cross-modality (text + image + audio + video) calibrated fusion with abstention.
- Conformal prediction for multimodal detection fusion was not covered by the sources retrieved. One text-domain conformal paper surfaced, "Watermark in the Classroom" ([arXiv 2507.23113](https://arxiv.org/pdf/2507.23113)), but it was not read in depth.

---

## 4. Cross-modal consistency detection (AV sync, caption-image, physics, lighting/shadow, world knowledge)

### Takeaway
Cross-modal and physical-consistency checks are moving into MLLM detectors: physics-law CoT, image-text DGM4 reasoning and audio-visual MoE. Vendors (Reality Defender, GetReal) market cross-channel correlation and forensic analysis. However, this session found little quantified evidence on how much these checks add over artifact detectors.

### Cited Findings
- FakeVLM-R1 trains an MLLM to reason about **physical laws** via CoT for synthetic image detection — [arXiv 2605.30062](https://www.alphaxiv.org/abs/2605.30062)
- Evidence-grounded reasoning for image-text manipulation (DGM4) — [arXiv 2608.08009](https://www.alphaxiv.org/abs/2608.08009)
- Audio-visual sparse MoE (DF-MoE) — [arXiv 2608.23363](https://www.alphaxiv.org/abs/2608.23363)
- GetReal Security (co-founded by Hany Farid, its Chief Science Officer) combines "AI, statistical methods, and digital forensics." Farid describes the focus as the "presentation layer" (images, audio, video); text is not in scope. Products: Prepare, Inspect (on-demand forensic analysis of audio, video, voice and image), Protect (real-time analysis of audio and video streams) and Respond (human expert investigation). $17.5M Series A, March 2025 **[VENDOR CLAIM]** — [TechCrunch, Mar 2025](https://techcrunch.com/2025/03/26/has-getreal-cracked-the-code-on-ai-deepfakes-18m-and-an-impressive-client-list-says-yes); [GetReal launch release](https://technode.global/prnasia/getreal-security-launches-automated-forensic-analysis-platform-to-help-defend-against-ai-powered-deception-deepfake-fraud-and-identity-manipulation)

### Inferences
- Semantic and physical checks (shadows, perspective, AV sync, caption consistency) are likely the most generator-agnostic signals, because they do not depend on any generator's fingerprint. They are therefore a core pillar for a general detector, complementary to low-level artifact experts. Deep Residual Injection's observation that semantic inconsistencies are disappearing ([arXiv 2606.15880](https://www.alphaxiv.org/abs/2606.15880)) cuts the other way: both signal types are needed.

### Gaps
- Farid's geometric forensics (vanishing points, shadow and lighting consistency) was not retrieved as a primary source this session. Whether GetReal automates those checks is undocumented in the sources found.
- No quantified study was found on the marginal value of cross-modal checks on in-the-wild sets.

---

## 5. Industry systems: claims, independent evaluations and disclosed architectures

### Takeaway
Vendors claim 98–99%+ accuracy. The one rigorous independent 2025 audit found that only a few tools (Reality Defender, AI or Not, Is It AI) performed well on real political deepfake *images*, that every tool degraded on *video*, and that four commercial tools scored below 65% accuracy. Provenance systems (SynthID, C2PA, OpenAI's DALL-E classifier) are near-perfect on their own generator's output but near-blind to other generators.

### Cited Findings
**Independent audit: "Fit for Purpose? Deepfake Detection in the Real World" (Purdue, Oct 2025; data from the Political Deepfakes Incident Database through Sept 2025; 232 images, 173 videos) [INDEPENDENT]** — [arXiv 2510.16556](https://arxiv.org/html/2510.16556v2)
- Commercial, image (ACC / AUC / FAR %): Reality Defender 93.51 / 95.82 / 5.53 (best); AI or Not 89.22 / 95.01 / 12.00; Is It AI 89.61 / 96.15 / 12.00; Hive Moderation 83.62 / 94.47 / 18.50; Winston 61.64 / 85.73 / 43.50; Illuminarty 49.37 / 70.48 / 57.07; Incode 91.07 / 52.70 / 2.56 (rejects some samples).
- Commercial, video: Hive 44.51 / 77.98 / **65.96 FAR**; AI or Not 75.14 / 59.42 / 17.02; Incode 77.27 / 44.74 / 10.53. The authors report "worse-than-dummy accuracy on video" for all tools.
- Government (DARPA SemaFor-era) detectors performed worst (e.g., KitwareDetector image FAR 99.42%). The authors attribute this to stale training and lack of maintenance. Best academic AUC was about 74.8 (image) and 73.7 (video).
- Quote: "several companies claim more than 98 or 99% accuracy," while four tested tools scored below 65%. One vendor advertised localization that did not work even on upgraded plans.
- Caveat: the dataset is heavily skewed to fakes (214 fake / 18 real images), so accuracy flatters "flag everything" detectors.

**Reality Defender [VENDOR CLAIM]**: multi-model ensemble across audio, image and video; SDK powered by NVIDIA — [Reality Defender](https://www.realitydefender.com/blog/multiple-detection-models); [SDK](https://www.realitydefender.com/insights/reality-defender-brings-deepfake-detection-to-developers-with-new-sdk-powered-by-nvidia)

**TrueMedia.org (nonprofit)**: shut down its free detector in January 2025, citing operating costs, and open-sourced its image, video and audio detection models, web app and social-media bot under the MIT license. The repositories are as-is and unmaintained — [TrueMedia shutdown post](https://truemedia.org/post/shutting-down-truemedia); [open-source release](https://www.truemedia.org/post/open-source-release); [GeekWire](https://www.geekwire.com/2025/truemedia-org-plans-to-shutter-and-open-source-its-ai-deepfake-detector-etzioni-hints-at-new-startup/). A later GeekWire report says Georgetown University's McCourt School would take over and relaunch the tool — [GeekWire](https://www.geekwire.com/2025/truemedia-is-back-deepfake-detection-tool-revived-now-managed-by-georgetown-university/). **Unverified:** whether the relaunch actually happened.

**Google SynthID Detector**: announced at I/O on May 20, 2025 as a portal for content made with Google AI, initially limited to testers and journalists — [Google blog](https://blog.google/technology/ai/google-synthid-ai-content-detector/). Gemini-app image verification arrived in November 2025: Gemini checks for SynthID and adds its own reasoning for context — [Google blog](https://blog.google/technology/ai/ai-image-verification-gemini-app/). Secondary reports say a public portal opened in May 2026 covering image, video and audio, with partner watermarks (OpenAI, NVIDIA, Kakao named; Apple reported but unconfirmed). They also report 50M Gemini verifications, expansion to Search and Chrome, and more than 1M requests per day **[VENDOR CLAIM via secondary press; verify]** — [eWeek](https://www.eweek.com/news/googles-synthid-detector-goes-public-with-openai-and-nvidia-support/); [PPC Land](https://ppc.land/googles-synthid-detector-gains-public-access-and-covers-4-companies/). Key limit: a negative scan cannot certify authenticity, because other generators leave no compatible watermark.

**OpenAI DALL-E 3 classifier [VENDOR CLAIM, May 2024]**: identifies about 98% of DALL-E 3 images, with under 0.5% of non-AI images mis-tagged. It flags only about 5–10% of images from *other* generators, and performance drops under edits such as hue changes. Access is limited to a researcher program. C2PA metadata is added separately — [OpenAI](https://openai.com/index/understanding-the-source-of-what-we-see-and-hear-online); [ZDNet](https://www.zdnet.com.au/article/openais-new-tool-can-detect-its-own-dall-e-3-ai-images-but-theres-a-catch/)

**Deezer (AI music)**: launched AI-music detection in January 2025, when about 10% of uploads (around 10K per day) were AI. Began public track tagging in June 2025 as the first streamer to do so. Figures rose to about 34% by late 2025 (13.4M songs tagged in 2025) and to **44% of daily uploads (about 75K per day) by April 2026**. AI tracks are only about 1–3% of streams, and up to 70–85% of streams on fully-AI tracks are detected as fraudulent. Deezer began licensing the detector commercially (first partner: Sacem) **[VENDOR CLAIM]** — [Deezer newsroom](https://newsroom-deezer.com/2025/06/deezer-launches-worlds-first-ai-tagging-system-for-music-streaming/); [TechCrunch Apr 2026](https://www.techcrunch.com/2026/04/20/deezer-says-44-of-songs-uploaded-to-its-platform-daily-are-ai-generated/); [MBW](https://www.musicbusinessworldwide.com/75000-ai-generated-tracks-now-flood-deezer-daily-representing-44-of-all-new-uploads-to-the-platform/). Sources differ slightly on the late-2025 share (30% vs 34%) and on the fraud percentage.

**Text detectors (GPTZero, Turnitin, Copyleaks, Pangram, Originality.ai)**
- **[INDEPENDENT]** A 2026 Springer study (*International Journal for Educational Integrity*) compared GPTZero, Pangram, Copyleaks and Turnitin. Turnitin, Copyleaks and Pangram produced 0% false positives on fully human papers, and GPTZero produced a small false-positive rate. On **hybrid (human + AI) papers, GPTZero classified all 40 as false negatives (0% accuracy)** — [Springer 2026](https://link.springer.com/article/10.1007/s40979-026-00226-w)
- **[VENDOR CLAIM]** Turnitin claims under 1% false positives — [Wikipedia summary](https://en.wikipedia.org/wiki/Artificial_intelligence_content_detection). GPTZero's own 2026 paper reports no false positives across groups on its student-essay corpus — [arXiv 2602.13042](https://arxiv.org/pdf/2602.13042)
- Bias: Common Sense Media reported false-positive rates of 20% for Black students, 10% for Latino students and 7% for White students. Liang et al. (Stanford, 2023) found non-native English writing is systematically misclassified as AI (both via [Wikipedia](https://en.wikipedia.org/wiki/Artificial_intelligence_content_detection); primary sources not fetched)
- Explainable text detection: "Show, Don't TELL" (2026) — [arXiv 2605.27921](https://arxiv.org/pdf/2605.27921)

**Media Intelligence Platform (2026)**: an arXiv system paper on multimodal detection of synthetic and manipulated content (not read in depth) — [arXiv 2610.27974](https://arxiv.org/pdf/2610.27974)

### Inferences
- The disclosed industry architecture pattern is **provenance (watermark / C2PA) checks plus an ensemble of per-modality forensic classifiers plus human analyst escalation** (GetReal "Respond"; Reality Defender ensemble). The two halves are complementary: provenance gives high precision on cooperative generators, and forensics covers everything else, but poorly on video.
- Image detection is commercially mature. Video, and especially real-world political video, remains the weakest modality across all vendors.
- For text, false negatives on human-AI hybrid text are as serious a problem as false positives.

### Gaps
- Not retrieved this session (no sourced figures): **Hive** architecture disclosures, **Sensity** independent tests, **Intel FakeCatcher** (PPG blood-flow based, claimed 96%; unverified here), **Microsoft** (Azure content integrity / Content Credentials tools), **Pindrop Pulse** and **Resemble Detect** voice-detection claims or independent tests, **Originality.ai** and **Copyleaks** independent tests beyond the Springer study. The writer should treat these as uncovered or verify them separately.
- Deepfake-Eval-2024's per-vendor commercial numbers were not obtained (the PDF exceeded the fetch limit), and the abstract names no vendors.

---

## 6. Lessons from deployment: Deepfake-Eval-2024, false-positive scandals, platform labelling

### Takeaway
In-the-wild content breaks academic detectors (roughly 45–50% relative AUC drop). Commercial and fine-tuned detectors do better but still trail human forensic analysts. Platform labelling relies on C2PA metadata and self-disclosure, and audits show it misses most AI content, including content made with the platforms' own tools.

### Cited Findings
- **Deepfake-Eval-2024 (TrueMedia.org data; Chandra et al.) [INDEPENDENT-ish, in-the-wild]**: 45 h video, 56.5 h audio and 1,975 images from 88 websites in 52 languages. Open-source SOTA detectors lost about **50% AUC on video, 48% on audio and 45% on image** relative to the academic benchmarks they were originally tested on. Commercial and fine-tuned models do better but "do not yet reach the accuracy of deepfake forensic analysts" — [arXiv 2503.02857](https://arxiv.org/abs/2503.02857v4). Secondary summaries report a maximum off-the-shelf open-source AUC of about 0.58 (search snippet; not verified against the PDF table). The dataset is on GitHub (nuriachandra/Deepfake-Eval-2024).
- A 2026 audio-deepfake paper re-confirms the roughly 50% audio AUC drop and examines newer TTS — [arXiv 2601.20510](https://arxiv.org/pdf/2601.20510)
- Purdue political-deepfake audit: government detectors degraded through lack of maintenance, and video is weakest everywhere — [arXiv 2510.16556](https://arxiv.org/html/2510.16556v2)
- **Platform labelling audits**: Indicator's late-2025 audit found that Google and Meta often failed to label content made with their own gen-AI tools. None of the Meta AI images tested returned Content Credentials in C2PA Verify. TikTok labelled none of the test videos made with Google, Meta AI or OpenAI tools — [MediaNama](https://www.medianama.com/2025/11/223-audit-social-media-google-meta-ai-labelling/). IEEE Spectrum reports that C2PA watermarks and IPTC labels can be stripped in about 2 seconds or via a screenshot — [IEEE Spectrum](https://spectrum.ieee.org/meta-ai-watermarks)
- YouTube auto-applies "AI-generated" labels when C2PA metadata is present and uses SynthID. Meta uses IPTC metadata, invisible watermarks on Meta AI images and self-disclosure. TikTok adds C2PA to content from its own tools and has tested an invisible watermark since November 2025 (secondary sources) — [UK Commons Library briefing, Jan 2026](https://researchbriefings.files.parliament.uk/documents/CBP-10467/CBP-10467.pdf); [TechTimes, Jul 2026](https://www.techtimes.com/articles/320282/20260713/tiktok-has-labeled-3-billion-ai-videos-here-what-research-says-they-miss.htm). TikTok label counts conflict (1.3B vs 3B), so treat the larger figure as unverified.
- TrueMedia's shutdown shows the cost problem for free, nonprofit detection services — [GeekWire](https://www.geekwire.com/2025/truemedia-org-plans-to-shutter-and-open-source-its-ai-deepfake-detector-etzioni-hints-at-new-startup/)

### Inferences
- Lessons for an AGD: (1) evaluate on in-the-wild, multilingual, compressed, re-shared content, not academic sets; (2) report FPR at fixed operating points and MCC; (3) keep humans in the loop for high-stakes verdicts; (4) never treat "no watermark found" as "authentic"; (5) budget for continuous maintenance, since unmaintained detectors decay toward chance.

### Gaps
- Turnitin student false-accusation "scandal" coverage (specific 2025–2026 cases, university policy reversals) was not retrieved with primary sources this session.
- No primary platform documentation (Meta, YouTube, TikTok help pages) was fetched. The platform practices above come from secondary sources.

---

## 7. Continual learning and generator-drift handling

### Takeaway
2026 saw a surge in continual and incremental detection papers across image, video, audio, music and multimodal forgery, plus test-time adaptation. Deezer-style enrollment of new generators is emerging. Fairness degradation under continual learning has been flagged as a new risk.

### Cited Findings
- DECODE: representation and decision degradation in continual AIGI detection (Fudan, Jul 2026) — [arXiv 2607.27882](https://www.alphaxiv.org/abs/2607.27882)
- EvoKnow: continual knowledge evolution for AIGI detection without heavy replay (Xiaohongshu, Oct 2026) — [arXiv 2610.11381](https://www.alphaxiv.org/abs/2610.11381)
- Continual *video* deepfake detection preserving spatial and temporal knowledge (Sept 2026) — [arXiv 2609.03446](https://www.alphaxiv.org/abs/2609.03446)
- ARISE: continual *multimodal* forgery detection anchored on authentic references. It rejects the static assumption that training attacks approximate deployment attacks — [arXiv 2610.36509](https://www.alphaxiv.org/abs/2610.36509)
- RF-Prompt: continual audio deepfake detection — [arXiv 2609.37586](https://www.alphaxiv.org/abs/2609.37586)
- IncrementDET: continual AI-music detection **via enrollment** of new generators (UChicago / Fudan, Nov 2026) — [arXiv 2611.32023](https://www.alphaxiv.org/abs/2611.32023)
- DEDCA: test-time adaptation for unseen generators — [arXiv 2611.16307](https://www.alphaxiv.org/abs/2611.16307)
- "Time to Fake It": continual learning **intensifies unfairness** in deepfake detection (Univ. Bremen, Oct 2026) — [arXiv 2610.21974](https://www.alphaxiv.org/abs/2610.21974)
- Learning continuous source responses for generalizable AIGI detection (Ant Group, Sept 2026) — [arXiv 2609.14316](https://www.alphaxiv.org/abs/2609.14316)
- Reality Defender claims rapid adaptation to new generators via its ensemble **[VENDOR CLAIM; no evidence published]** — [Reality Defender](https://www.realitydefender.com/blog/multiple-detection-models)

### Inferences
- A general detector needs a "generator onboarding" pipeline: few-shot enrollment of new generator samples, replay-light continual updates, real-reference anchoring (authentic data changes more slowly than fakes), TTA for unknown generators and fairness regression tests at each update.

### Gaps
- No vendor discloses its onboarding latency (time from a new generator's release to detection coverage) with evidence.

---

## 8. What a "breakthrough architecture" for a general detector looks like (2025–2026 literature and practitioners)

### Takeaway
The literature converges on a layered, agentic system rather than a single monolithic classifier: (1) provenance and watermark checks; (2) a bank of calibrated specialist forensic experts per modality and artifact; (3) a foundation-model backbone (MLLM / DINOv3-class) injected with low-level forensic signals; (4) an RL-trained reasoning orchestrator that calls tools, checks cross-modal and physical consistency, and outputs *verifiable*, grounded evidence; (5) calibration, abstention and human escalation; (6) continual generator onboarding. No published system yet implements all six across text, image, audio, video and documents.

### Cited Findings
- All-in-one MLLM reasoning across image, video and text (IVT-Guard) — [arXiv 2609.33585](https://arxiv.org/abs/2609.33585); unified image + video via pure RL (BusterX++) — [arXiv 2507.14632](https://arxiv.org/abs/2507.14632)
- Verifiable evidence over speculative rationales (Defake-o3) — [arXiv 2608.16259](https://arxiv.org/abs/2608.16259); cue supportability — [arXiv 2610.16452](https://www.alphaxiv.org/abs/2610.16452)
- Agentic tool-use forensics (FACT; agentic tool-augmented reasoning; Antiphony with real-video calibration) — [2609.05876](https://www.alphaxiv.org/abs/2609.05876), [2609.39066](https://www.alphaxiv.org/abs/2609.39066), [2611.29999](https://www.alphaxiv.org/abs/2611.29999)
- Injecting low-level forensic signals into MLLMs — [arXiv 2606.15880](https://www.alphaxiv.org/abs/2606.15880); frozen foundation features generalize well — [arXiv 2608.04935](https://www.alphaxiv.org/abs/2608.04935)
- Practitioner view (Reality Defender): one architecture that scores every channel and correlates them, beating single-channel tools **[VENDOR CLAIM]** — [Reality Defender](https://www.realitydefender.com/insights/why-single-channel-deepfake-detection-leaves-a-gap). GetReal pairs automated forensics with human expert response **[VENDOR]** — [TechCrunch](https://techcrunch.com/2025/03/26/has-getreal-cracked-the-code-on-ai-deepfakes-18m-and-an-impressive-client-list-says-yes)
- Evaluation discipline: MCC, specificity and threshold calibration (VendorBench-100) — [arXiv 2607.06254](https://arxiv.org/abs/2607.06254); in-the-wild benchmarks (Deepfake-Eval-2024) — [arXiv 2503.02857](https://arxiv.org/abs/2503.02857v4); unified multimodal social-media benchmark (Omni-Fake) — [arXiv 2605.01638](https://www.alphaxiv.org/abs/2605.01638)
- Watermark-only approaches are bounded: SynthID's negative result is not proof of authenticity — [Google blog](https://blog.google/technology/ai/google-synthid-ai-content-detector/). OpenAI's classifier catches only about 5–10% of other generators' images — [OpenAI](https://openai.com/index/understanding-the-source-of-what-we-see-and-hear-online)

### Inferences
- The concrete breakthrough opportunity is to **extend the agentic, RL-verified-evidence pattern to audio and documents and to fuse with calibrated abstention**. Specifically: an MLLM orchestrator whose RL reward combines verdict correctness, evidence-verifier grounding (Defake-o3 style), evidence-verdict consistency (IVT-Guard style) and calibration penalties, operating over a tool library of specialist detectors plus provenance readers, with real-reference anchoring for continual updates.
- Adversarial robustness of the orchestrator itself, including typographic and prompt injection via in-media text ([arXiv 2609.39662](https://www.alphaxiv.org/abs/2609.39662)), becomes a new attack surface that single-purpose classifiers did not have.

### Gaps
- There is no independent evidence yet that any agentic or RL reasoning detector beats commercial ensembles in the wild.
- Cost and latency trade-offs for MLLM-orchestrated detection at platform scale (millions of items per day, cf. SynthID's reported 1M+ requests per day) are not quantified in the sources found.
