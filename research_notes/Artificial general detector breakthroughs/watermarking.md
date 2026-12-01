# Cooperative Watermarking for AI-Generated Content (Text, Image, Audio, Video): 2024–2026 Frontier, Attacks, Deployment, and Integrable Detectors

Research date: 2026-12-01. Scope: watermarking as one evidence pillar of an "Artificial General Detector" (AGD). Sources: arXiv papers (read via alphaXiv full text or page extraction), vendor pages, and news. Where a fact comes from a secondary source or from background knowledge I did not re-read in this session, it is marked **[unverified]** or **[secondary]**.

---

## 1. Text watermarking: what exists and what a detector can run (KGW, SynthID-Text, Unigram, semantic, distortion-free/cryptographic, localization, ByteMark, proportion inference)

### Takeaway
Token-level, keyed, sampling-time watermarks (the KGW green/red-list family and the distortion-free Gumbel/SynthID family) are mature and deployed. Google uses SynthID-Text in Gemini, and Anthropic has used a SynthID-Text variant in Claude since August 2026. Every deployed text detector needs the provider's secret key, so third parties cannot verify text marks yet. The 2026 research frontier has moved from asking "is there a watermark?" to asking where it is and how much of the text carries it: localization (SPOT, TextSeal), simultaneous proportion bounds (SACT), and tokenizer-independent detection (ByteMark, which defines the mark on UTF-8 bytes so one public spec can serve many models). A semantic/sentence-level detector essentially fails when its embedding model is swapped (4–9% TPR). A token-level detector fails the same way when its tokenizer is swapped (1–6% TPR). The AGD therefore cannot detect "generic watermarks". It needs a scheme-specific, key-specific (or public-key) detector for each provider.

### Cited Findings

**Classic and deployed schemes**
- KGW (Kirchenbauer et al., ICML 2023). A secret key and the previous token(s) seed a PRF that splits the vocabulary into γ|V| "green" and the rest "red" tokens. Green logits get +δ. Detection uses a z-test, z = (n_green − γL)/√(Lγ(1−γ)). KGW2-SelfHash (h=3 with self-seeding) was the recommended robust variant. — [Jovanović et al., arXiv 2402.19361, §2](https://arxiv.org/abs/2402.19361)
- Unigram-Watermark (Zhao et al.) uses h=0, so the green list is fixed and depends only on the key. It was introduced for quality guarantees and scrubbing robustness. Its spoofing risk was hypothesized to be insignificant, but Jovanović et al. show spoofing succeeds at roughly 80% (see Section 2). — [arXiv 2402.19361](https://arxiv.org/abs/2402.19361); [Nemecek et al., arXiv 2609.09604 (ref. [30], arXiv 2306.17439)](https://arxiv.org/abs/2609.09604)
- Two families are now standard terminology. *Distortion-based* schemes (KGW, Unigram) bias the distribution and carry a measurable perplexity cost. *Distortion-free* schemes (Aaronson/Gumbel-max, Kuditipudi et al. arXiv 2307.15593, SynthID-Text non-distortionary mode) leave each single response's distribution unchanged, so their signal depends entirely on entropy. The signal is weak or absent in code, structured output, and short factual answers. — [arXiv 2609.09604, §III-A](https://arxiv.org/abs/2609.09604)
- Cryptographic variants: "undetectable" watermarks (Christ, Gunn, Zamir, COLT 2024) make marked and unmarked text computationally indistinguishable. Publicly detectable watermarks (Fairoze et al., arXiv 2310.18491) let anyone verify with a public key without being able to forge. — [arXiv 2609.09604 refs [31],[32]](https://arxiv.org/abs/2609.09604)
- SynthID-Text (Dathathri et al., *Nature* 634:818–823, 2024) samples several candidate tokens, assigns each a keyed pseudorandom g-value from the preceding tokens, and runs a tournament. The number of tournament layers sets the strength. The detector scores the mean g-value. It is zero-bit, so it carries no payload. It was evaluated live on ~20 million Gemini responses and is "the only scheme of either family deployed at consumer scale" (as of Sept 2026, before Claude). — [Nature paper](https://www.nature.com/articles/s41586-024-08025-4); [arXiv 2609.09604 §III-A](https://arxiv.org/abs/2609.09604)

**How to run SynthID-Text in Hugging Face Transformers (integration detail)**
- Generation uses `SynthIDTextWatermarkingConfig(keys=[...], ngram_len=5)` passed to `model.generate(..., watermarking_config=..., do_sample=True)`. The logits processor `SynthIDTextWatermarkLogitsProcessor(ngram_len, keys, sampling_table_size, sampling_table_seed, context_history_size, device, ...)` hashes the n-gram context to sample g-values and skips repeated contexts. — [HF Transformers generation_utils docs](https://huggingface.co/docs/transformers/main/en/internal/generation_utils)
- Detection pattern: load a trained `BayesianDetectorModel.from_pretrained(...)`, rebuild `SynthIDTextWatermarkLogitsProcessor(**detector_model.config.watermarking_config)`, wrap both in `SynthIDTextWatermarkDetector(detector_model, logits_processor, tokenizer)`, and call it on `input_ids`. It returns a probability, not a hard label. The only public checkpoint shown is `joaogante/dummy_synthid_detector`, which is a test artifact. **[secondary: code from a reader comment on the HF blog; the blog says a Bayesian detector class and an end-to-end training example (examples/research_projects/synthid_text) are provided]** — [HF blog "Introducing SynthID Text"](https://huggingface.co/blog/synthid-text)
- Limitations stated by HF/Google:
  - Each watermarking configuration (keys plus tokenizer) needs its own trained detector, and they recommend at least 10k examples to train one.
  - The watermark is weaker on factual responses.
  - Detector confidence "can drop substantially" under thorough rewriting or translation.
  - It survives cropping, small word changes, and mild paraphrasing.
  
  Implication: the open-source code lets you detect only text **you** watermarked with **your** keys. You cannot detect Gemini or Claude text, because their keys are private. — [HF blog](https://huggingface.co/blog/synthid-text)
- Reference implementation: the GitHub repo google-deepmind/synthid-text, integrated into a widely used open-source library. — [arXiv 2609.09604 ref. [23]](https://arxiv.org/abs/2609.09604)
- An independent family-level evaluation of open-source SynthID-Text on two open-weight models found:
  - On prose, the effect of the watermark "does not exceed that of changing the sampling seed".
  - On code, the cost is ≤3 points of correctness on one model and below measurement on the other, "while detection remains near chance" (code has too little entropy).
  
  — [Nemecek, Chaudhary, Ayday, arXiv 2609.09604](https://arxiv.org/abs/2609.09604)

**Semantic / sentence-level watermarks (SemStamp, k-SemStamp, SimMark, AliMark)**
- These embed at the sentence-embedding level to resist paraphrase. With their own embedding model they reach >90% TPR at 1% FPR: SimMark 91.8, SemStamp 99.1, k-SemStamp 96.6, AliMark 99.8. With a *replacement* embedding model, TPR collapses to SimMark 9.2, SemStamp 3.8, k-SemStamp 3.7, AliMark 6.5. — [ByteMark, arXiv 2610.14427, Table 3](https://arxiv.org/abs/2610.14427)
- A 2026 attack paper argues that semantic detectors observe only attacker-supplied text and can be manipulated, for example by reordering. It proposes order-robust detection over sub-sentence units. — [arXiv 2608.27666 (abstract only)](https://www.alphaxiv.org/abs/2608.27666)

**New 2026 production-grade scheme: TextSeal (Meta, May 2026)**
- TextSeal is Gumbel-max plus *dual-key generation*: a second key is chosen with probability α, which restores diversity while staying distortion-free. It adds entropy-weighted detection, using a small proxy LM to estimate entropy, and multi-region localization with a dyadic-window cover search plus Bonferroni ensemble. — [Sander et al., arXiv 2605.12456](https://arxiv.org/abs/2605.12456)
- Reported numbers:
  - Detects a single 400-token watermarked block diluted in 12,000 tokens (30×) at −log10 p > 4, whereas global detectors fail beyond about 4,000 tokens.
  - Detects up to 3 fragments of 400 tokens split across an 8,000-token document.
  - 63.3% TPR at 0.1% FPR on multilingual QA with GPT-OSS-20B.
  - Overhead ≈0.07 ms/token (≤0.3%), described as 3× faster than SynthID tournament sampling.
  - FPR calibrated on 1M unwatermarked Wikipedia passages.
  - 6,000-pair human study in 5 languages found output statistically equivalent to unwatermarked text.
  
  Code: github.com/facebookresearch/textseal. — [arXiv 2605.12456](https://arxiv.org/abs/2605.12456); [arXiv 2610.12106](https://arxiv.org/abs/2610.12106)

**Watermark localization in mixed-source text (arXiv 2608.14906, Aug 2026)**
- Blanchet, Cai, Li, Liu, Long, Su (Stanford/UPenn) frame localization as token-level multiple testing on pivotal statistics Y_t. They prove phase transitions in terms of sparsity exponent p (surviving fraction ≈ n^−p), next-token concentration q, and vocabulary growth α:
  - Global detection is possible iff max{p+q, 2p+q−α} < 1.
  - Discovery (token-level localization with vanishing FDR) is possible iff p < α and p+q < 1. This is strictly harder than detection and impossible with a fixed vocabulary.
  - Consistent classification of all tokens is impossible for coordinatewise pivot rules.
  
  The proposed SPOT algorithm (Scanning Pivots Over Thresholds) is adaptive and boundary-optimal. On OPT-1.3B under substitution, insertion, deletion, adversarial, and round-trip translation edits, it beats the prior AOL locator on IoU/TPR at T=1. The plug-in version degrades at low temperature (T≤0.5) because the surviving-fraction estimator becomes inaccurate. — [arXiv 2608.14906](https://arxiv.org/abs/2608.14906)
- Related 2026 work:
  - FissionGuard: sequential FDR-controlled testing of local watermark proportions. [arXiv 2610.11625](https://www.alphaxiv.org/abs/2610.11625)
  - Query-efficient scan-and-search localization. [arXiv 2611.02030](https://www.alphaxiv.org/abs/2611.02030)
  - "Detecting Is Not Counting" (CountScan), on the limits of certifying how many positions match. [arXiv 2611.07888](https://www.alphaxiv.org/abs/2611.07888)
  
  These were read at abstract level only.

**Watermark proportion inference (arXiv 2611.32674, Nov 2026)**
- He, Zhao, Sun, Xia (Zhejiang/Michigan) develop *structure-adaptive closed testing* (SACT). It gives simultaneous lower confidence bounds on the fraction of tokens that retain a watermark signal, valid jointly for the full document **and any passages a reviewer selects post hoc**. The bounds have finite-sample validity under a conditional null even when the working model is misspecified, and SACT shows higher power than competitors in simulations over two watermark mechanisms. Typical use: "at least X% of this paragraph is model-generated". — [arXiv 2611.32674](https://arxiv.org/abs/2611.32674)

**Byte-level / cross-tokenizer detection: ByteMark (arXiv 2610.14427, Oct 2026)**
- Wang & Li (Penn State). ByteMark defines the watermark signal on the **UTF-8 bytes** of the published text. Models with different tokenizers embed it under "one public specification and key", and "a single detector verifies the text from the text and key alone." — [arXiv 2610.14427](https://arxiv.org/abs/2610.14427)
- TPR at 1% FPR (Table 2):
  - ByteMark: 99.5 / 99.3 / 99.6 (C4 / Wikipedia / LFQA), unchanged across tokenizers.
  - With a *replacement* tokenizer: KGW 1.5/1.3/1.7, SynthID 0.6/0.6/0.6, SIR 1.7/5.9/2.2, EXP 1.6/1.2/1.3, ITS 0.8/0.8/1.0.
  - With the matched tokenizer, all are 96.5–100.
  
  Searching over K candidate tokenizers inflates FPR to about 1−(1−α)^K unless Bonferroni-corrected, which costs power. ByteMark remains detectable when "participating" models continue or rewrite the text and re-embed the mark. — [arXiv 2610.14427, Tables 2–4, §4](https://arxiv.org/abs/2610.14427)

### Inferences
- For the AGD, a text watermark module must be a **registry of per-provider verifiers**: scheme, key access (private API or public key), and tokenizer. A watermark test run with the wrong tokenizer or embedding model is close to useless (≤6% TPR), and naive multi-tokenizer search inflates false positives.
- The 2026 statistics papers (SPOT, SACT, TextSeal localization) give the AGD what it needs to report **which spans** are likely generated and **lower-bounded proportions** with FDR or simultaneous guarantees. This fits mixed human/AI documents far better than a document-level yes/no.
- Low-entropy content (code, short factual answers) gives near-chance detection even for the deployed scheme. The AGD should treat absence of a watermark in such content as uninformative.

### Gaps
- I did not find an official, documented minimum text length for reliable SynthID-Text or Claude detection. Anthropic says only that detection is unreliable on short samples.
- I did not verify the exact Transformers version that introduced SynthID-Text. I believe it was v4.46 (Oct 2024) **[unverified]**.
- I found no primary source for the SimMark or SemStamp arXiv IDs in this session. Their robustness numbers above come only from the ByteMark baseline table.

---

## 2. Attacks on text watermarks: paraphrase, translation, stealing/spoofing, scrubbing, impossibility, with reported numbers

### Takeaway
Every text watermark can be removed by a sufficiently thorough rewrite, and vendors concede this. What varies is cost and quality. Key results:
- Plain paraphrasing of long texts is not enough against strong schemes.
- Watermark stealing (about $42 of API queries) enables both spoofing and scrubbing at >80% success on KGW-family schemes.
- Character-level perturbations, RL-trained attackers, and translation further degrade detection.
- "Watermarks in the Sand" argues that strong watermarking is impossible under natural assumptions.

Split-key public detection (Meta, Oct 2026) shows that a public detector adds little removal risk beyond what rephrasing already achieves, but it does enable forgery. That forgery can be caught with a private second key.

### Cited Findings
- **Watermark stealing (Jovanović, Staab, Vechev, ICML 2024).** "For under $50 an attacker can both spoof and scrub state-of-the-art schemes previously considered safe, with average success rate of over 80%." Key figures:
  - The attacker uses 30,000 queries, costing $42 at Jan-2024 ChatGPT prices.
  - Spoofing KGW2-SelfHash reaches >80% FPR*@1e-3 (spoofed texts accepted as watermarked at 10^−3 FPR, high-quality texts only).
  - Imprinting the watermark onto existing text via DIPPER achieves ≥74% spoofing.
  - Scrubbing long (>1000-token) KGW2-SelfHash texts: plain DIPPER succeeds ~0–3%, boosted DIPPER 76–96% (FNR*@1e-3, P-SP ≥0.7). No baseline exceeds 25–30%.
  - Unigram, KGW-Soft and KGW2-Sum are scrubbed at 66–98% by the boosted attack.
  - Rotating up to 4 keys per response still allows 73% spoofing.
  
  The paper refutes the assumed spoofing-vs-scrubbing tradeoff. — [arXiv 2402.19361](https://arxiv.org/abs/2402.19361)
- **Watermarks in the Sand (Zhang, Edelman, Francati, Venturi, Ateniese, Barak, 2023; arXiv 2311.04378).** Impossibility of "strong" watermarking for generative models. **[Content summary from background knowledge, not re-read this session]:** if the attacker has a quality oracle and a perturbation oracle, a random walk over quality-preserving perturbations eventually removes any watermark. Its existence and citation are confirmed in [arXiv 2609.09604 ref. [37]](https://arxiv.org/abs/2609.09604).
- **Paraphrase and translation (family-level).** "Paraphrase and translation substantially reduce family-level detectability [Krishna et al. 2023; He et al. ACL 2024]; the mark largely survives light edits [Kuditipudi et al.]." — [arXiv 2609.09604, Table I](https://arxiv.org/abs/2609.09604)
- **Vaporizer (NTU, May 2026)** attacked three schemes:
  - Unigram/Provable-Robust: Pegasus paraphrase removed the watermark in 23% of samples (watermarked mean z=8.43 → 0.93), translation in 4–5%, synonym replacement in 1–4%.
  - SynthID-Text: removal rates of Pegasus 14%, synonym replacement 11%, word swap 9%, round-trip translation (DE/ES/FR) 2–3%. The mean g-score falls from 0.563 to about 0.51–0.54, against 0.501 for unwatermarked text.
  - Fairoze publicly-detectable cryptographic watermark: 100% removal under **every** attack, including single-word swaps.
  
  Attacks cost 7–16% BERTScore and sometimes 900%+ more grammar errors. This suggests stylometric and quality signals could complement watermarks. — [arXiv 2605.07481](https://arxiv.org/abs/2605.07481)
- **Public-detector risk (Milis, Sander, Souček, Huang, Fernandez; Meta/UMD, Oct 2026).** "Public detection improves removal only at small edit budgets, since plain rephrasing already strips the watermark at a lower quality cost, but it does enable forgery." The proposed *split-key* scheme exposes one key publicly and keeps one private. A test for public-vs-private score imbalance flags tampering, and "tampering with the released half stays detectable." Code: github.com/facebookresearch/textseal. — [arXiv 2610.12106](https://arxiv.org/abs/2610.12106)
- **Other 2025–2026 attack lines** (abstract-level only):
  - Character-level perturbations disrupt LLM watermarks. [arXiv 2509.09112](https://www.alphaxiv.org/abs/2509.09112)
  - RLCracker: adaptive RL attacks for worst-case evaluation. [arXiv 2509.20924](https://www.alphaxiv.org/abs/2509.20924)
  - Adaptive watermark stealing. [arXiv 2604.10893](https://www.alphaxiv.org/abs/2604.10893)
  - RLSpoofer. [arXiv 2604.11546](https://www.alphaxiv.org/abs/2604.11546)
  - Unified attack framework on statistical watermarks. [arXiv 2610.27653](https://www.alphaxiv.org/abs/2610.27653)
  - Certified targeted displacement of multi-bit watermarks (pinning an account ID on someone else) without the key. [arXiv 2610.18359](https://www.alphaxiv.org/abs/2610.18359)
  - MarkSec capability-aware attack evaluation. [arXiv 2609.16681](https://www.alphaxiv.org/abs/2609.16681)
- **Real-world episode (Aug–Sep 2026).** After Anthropic's announcement, a GitHub "watermarks-remover" repo gained >10,000 stars in a week "although no evidence of its effectiveness had been published". BleepingComputer reported that AI watermark removers "flood the web" and "almost none can prove they work". — [arXiv 2609.09604 §I, refs [14]–[16]](https://arxiv.org/abs/2609.09604)
- **Vendor concessions.** Anthropic says light editing "probably won't remove" the mark but "a complete rewrite of every word will". The mark is unreliable on short samples and sparser on factual passages. — [Anthropic, "How Claude's text watermarking works"](https://www.anthropic.com/news/claude-text-watermark)

### Inferences
- The AGD should treat a **positive** text-watermark hit as strong evidence of model involvement, subject to these caveats:
  - Spoofing is possible against KGW-family schemes. A split-key or cryptographic design mitigates this.
  - The mark records involvement, not authorship. Human text edited by Claude also carries it.
- The AGD should treat a **negative** result as weak evidence, because rewriting, translation, or low entropy remove the signal.
- Spoofing risk means a watermark hit should not by itself be used to *incriminate* a provider or user. Combining a split-key imbalance test or a provider-side private verification with the public check is the 2026 best practice.

### Gaps
- No public, independent robustness numbers exist for the *deployed* Gemini or Claude configurations, because neither offers a public scored detector. [arXiv 2609.09604](https://arxiv.org/abs/2609.09604) states this explicitly.
- I did not obtain quantitative results from RLCracker or the character-level paper in this session.

---

## 3. Image watermarking: Stable Signature, Tree-Ring, Gaussian Shading, WAM, TrustMark, SynthID-Image, WAVES/WARP, regeneration attacks; 2025–2026 state

### Takeaway
- **Post-hoc** image watermarks (SynthID-Image, TrustMark, WAM, Video Seal/PixelSeal, StegaStamp, InvisMark) now handle routine processing well: JPEG, resize, moderate crops, colour.
- They are **systematically broken by generative regeneration**. The WARP benchmark (ACM MM 2026, 32 methods × 34 attacks) finds that FLUX regeneration and rinsing push BER toward 0.5 for "the vast majority of post-hoc methods". MarkNull (Aug 2026) achieved 100% attack success against Google's production SynthID-Image at good visual quality.
- **In-generation** watermarks (Gaussian Shading, MaXsive, Tree-Ring, PRC) resist regeneration much better. They are still removable by latent-space attacks: MarkNull drives Gaussian Shading to 41.55% bit accuracy and Tree-Ring TPR to 43%. Tree-Ring is also forgeable.
- Non-right-angle rotation remains a major failure mode for many methods.

Conclusion: in 2026 no image watermark is robust against an adaptive adversary who has an open diffusion model.

### Cited Findings
- **Method landscape (WARP Table 2).**
  - Built-in (in-generation): Stable Signature (2023, fine-tuned VAE decoder, 48 bits), Tree-Ring (2023, zero-bit Fourier ring in initial noise), Gaussian Shading (2024, 256 bits in initial noise), METR, Ring-ID, MaXsive (2025).
  - Post-hoc: TrustMark (Adobe, 2023, 100 bits), InvisMark (Microsoft, 2024, 100 bits), Watermark Anything / WAM (Meta, 2024, 32 bits, localized), Video Seal (Meta, 2024, 256 bits), ChunkySeal (2025, 1024 bits), MaskWM, PixelSeal (Meta, 2025, 256 bits), SyncSeal (2025, a synchronization add-on).
  
  — [WARP, Abud et al., arXiv 2609.40031](https://arxiv.org/abs/2609.40031)
- **WARP results (Sept 2026; code github.com/ispras/wibe).**
  - The most severe degradation comes from regeneration: "Post-hoc methods are especially vulnerable… FLUX-based regeneration and rinsing attacks are among the most destructive… the watermark signal is largely replaced by newly generated content."
  - "Generative watermarks, especially Gaussian Shading and MaXsive, maintain significantly higher robustness under such conditions."
  - "Non-right-angle rotations are a particularly revealing failure mode."
  - Among post-hoc methods, StegaStamp is the most robust (at visible cost), Robust-Wide is "the most consistently resilient", and InvisMark is the most imperceptible.
  - Some methods robust to standard distortions are "highly vulnerable to re-embedding".
  - Mean TPR@0.01%FPR across attacks rises from 0.590 at 299×299 to 0.725 at 2040×1300. Regeneration attacks lose only 18% of their effectiveness at high resolution, versus about 50% for purification attacks.
  
  — [arXiv 2609.40031](https://arxiv.org/abs/2609.40031)
- **WAVES** (An et al., 2024) is the earlier stress-test benchmark that used an empirical non-watermarked reference set for FPR. WARP notes that older benchmarks "do not incorporate state-of-the-art deep and generative techniques." — [arXiv 2609.40031](https://arxiv.org/abs/2609.40031); WAVES arXiv ID 2401.08573 **[ID from background knowledge]**
- **MarkNull / MarkNull-A (Queen's/Waterloo, Aug 2026).** This model-agnostic, no-box, on-manifold latent attack uses an SD1.5 proxy.
  - Across eight multi-bit schemes, average bit accuracy falls to 53.14%, with chance at 50%.
  - Per scheme: Stable Signature 49.12%, Gaussian Shading 41.55%, PRC 51.18%, VINE 64.93%, SleeperMark 42.88%. Tree-Ring TPR@1%FPR drops from 100% to 43%.
  - Against **Google SynthID-Image** (20 Imagen-3 images, checked via the Gemini verification flow), MarkNull and most advanced baselines (DiffusionAttack, CtrlRegen+, NFPA, Imprint, UnMarker, NoisePrints) all achieved **100% ASR**. A simple VAE attack achieved 0%.
  - MarkNull-A runs at 0.50 s/image and about 6.3 GB VRAM. UnMarker needs >700 s/image.
  - The attack transfers to video watermarks (VideoShield, VideoMark), giving about 50% bit accuracy.
  - Code and weights are released on Zenodo. The authors state they disclosed the result to Google.
  
  — [arXiv 2608.10166](https://arxiv.org/abs/2608.10166)
- **Same paper, baseline figures.** UnMarker (S&P 2025) is effective against some post-hoc schemes but averages 91.81% bit accuracy, so it does not generalize. VAE and diffusion regeneration fail against VINE, SleeperMark and Gaussian Shading (>90% bit accuracy retained). — [arXiv 2608.10166, Table 2](https://arxiv.org/abs/2608.10166)
- **SynthID-Image (Google DeepMind, Oct 2025)** is post-hoc and model-independent: an encoder/decoder applied after generation. It "has been used to watermark over ten billion images and video frames across Google's services and its corresponding verification service is available to trusted testers" (as of Oct 2025). An external variant, SynthID-O, is "available through partnerships". In Google's own benchmark it leads on human-rated quality and robustness to 30 common transformations. — [arXiv 2510.09263](https://arxiv.org/abs/2510.09263)
- **Additional 2026 removal and forgery attacks** (abstract-level):
  - "One Prompt Is Enough": watermark laundering through foundation image models. [2609.01249](https://www.alphaxiv.org/abs/2609.01249)
  - Latent Frequency Masking. [2610.02010](https://www.alphaxiv.org/abs/2610.02010)
  - LiBRA. [2610.03166](https://www.alphaxiv.org/abs/2610.03166)
  - ProxyEraseAgent. [2610.11290](https://www.alphaxiv.org/abs/2610.11290)
  - Re-watermarking as a generic removal. [2605.16796](https://www.alphaxiv.org/abs/2605.16796)
  - Black-box Tree-Ring forgery reproduction. [2609.12909](https://www.alphaxiv.org/abs/2609.12909)
  - "Removing the Watermark Is Not Enough" (forensic stealth). [2605.09203](https://www.alphaxiv.org/abs/2605.09203)
  - RemTraceNet (forensic detection of removal attacks). [2609.31694](https://www.alphaxiv.org/abs/2609.31694)
- **Defence direction.** "Reject and Report" (Waterloo/Vector/KTH, Nov 2026) proposes forgery-evident undetectable watermarks for image models. [2611.25226](https://www.alphaxiv.org/abs/2611.25226), abstract only.
- **Open-licence benchmark (Oct 2026)** comparing PixelSeal, Video Seal 1.0, ChunkySeal, WAM, TrustMark B/C/P/Q, AudioSeal and others:
  - "PixelSeal gave the best balance for image and video watermarks and AudioSeal for audio."
  - "The error-correcting detector of every TrustMark variant fired on 5.9 to 15.3% of unmarked images, so a verifier should test the expected payload."
  - Licences: TrustMark, PixelSeal, Video Seal, ChunkySeal and WAM (SA-1B checkpoint) are MIT. The WAM COCO checkpoint is CC BY-NC. VINE has a non-commercial code licence.
  
  — [Kazempourradi et al., arXiv 2610.04151](https://arxiv.org/abs/2610.04151)

### Inferences
- Image watermark detection is high-precision evidence **when present**, provided payload/expected-key checks are used to control FPR. Absence means little against an adversary: one open-diffusion pass removes post-hoc marks, including SynthID-Image.
- The AGD should pair watermark checks with (a) C2PA manifests, (b) fingerprint/registry lookup, and (c) passive forensic detection, including detectors of *removal-attack traces* such as RemTraceNet. A regenerated image is still AI-generated, and passive detectors may catch it.
- Open-source detectors the AGD can integrate now are TrustMark, WAM, Video Seal/PixelSeal/ChunkySeal, Stable Signature, and InvisMark. These only detect content marked by those open models, for example by third-party apps that adopted them. They do not detect Google's, OpenAI's or Meta's production marks unless the vendor uses the open model.

### Gaps
- I did not find independent 2026 robustness numbers for the newest SynthID-Image version (post-MarkNull disclosure), or any Google response to MarkNull.
- I did not retrieve exact TrustMark or WAM numbers under FLUX regeneration from WARP's heatmaps. The text says only that most post-hoc methods go to near-chance BER.

---

## 4. Audio watermarking: AudioSeal, WavMark, SynthID-Audio; robustness to codecs and re-recording

### Takeaway
- Neural audio watermarks such as AudioSeal (Meta, localized and sample-level), WavMark, SilentCipher, Timbre, and Perth (Resemble AI, deployed in Chatterbox TTS) survive classical signal processing.
- Each is broken by some form of **neural re-synthesis**. Codec round-trips (EnCodec 24 kbps) remove WavMark, SilentCipher and Timbre. BigVGAN vocoding removes AudioSeal. Gaussian noise followed by generative speech enhancement removes nearly all six tested schemes (TPR ≤1.5% for five of six) at good perceptual quality.
- In a C2PA soft-binding benchmark, AudioSeal recovered the exact key on only 24% of attacked copies, versus 67% for the Chromaprint fingerprint. Fingerprints out-cover watermarks for audio.
- SynthID-Audio is deployed by Google, and OpenAI adopted it in July 2026, but no independent robustness numbers were found.
- 2026 research is moving watermarks into **codec latent space** to survive codec resynthesis.

### Cited Findings
- **AudioSeal** (Roman, Fernandez, Elsahar, Défossez, Furon, Tran, ICML 2024) was "the first audio watermarking" method designed for localized detection of voice cloning. It embeds a residual perturbation from an EnCodec-style encoder and has a detector that outputs sample-level localization scores. — [arXiv 2401.17264](https://arxiv.org/abs/2401.17264); [arXiv 2609.29040 §2.1](https://arxiv.org/abs/2609.29040)
- **Speech-enhancement attack (Waseda/Houston, Sept 2026).** Black-box, 200 LibriSpeech utterances, TPR@1%FPR. All six watermarks start at 99.5–100% TPR.
  - EnCodec 24 kbps: AudioSeal 100, WavMark 0, SilentCipher 1.5, Timbre 0, Perth 60, AlignMark 97.5.
  - BigVGAN v2: AudioSeal 0, WavMark 0, SilentCipher 5, Timbre 100, Perth 100, AlignMark 91.
  - AudioLDM regeneration: average 13.4, but UTMOS falls to 2.58.
  - LM-based generative speech enhancement alone (GenSE, UniSE) removes all except AlignMark (28.0% / 9.5%).
  - Gaussian noise at 10 dB plus UniSE: every watermark ≤6.5% TPR, with UTMOS 4.05, close to the clean-watermarked 4.01.
  
  Conclusion: "SE poses a serious threat to current audio watermarking methods." — [arXiv 2609.29040](https://arxiv.org/abs/2609.29040)
- **Further 2026 audio attacks** (abstract-level):
  - "Audio Pirates": black-box removal via diffusion priors. [2605.30614](https://www.alphaxiv.org/abs/2605.30614)
  - Training-free structural removal. [2608.16566](https://www.alphaxiv.org/abs/2608.16566)
  - Averaging collusion breaks personalized audio watermarks. [2611.04400](https://www.alphaxiv.org/abs/2611.04400)
  - Overwriting attacks (AAAI 2026), cited in [2609.29040](https://arxiv.org/abs/2609.29040).
  - "Deep audio watermarks are shallow" (2025): neural re-synthesis fully removes some watermarks, cited in [2609.29040](https://arxiv.org/abs/2609.29040).
- **Codec-latent defences (2026):**
  - Latent audio watermarking for codec resynthesis. [2609.25830](https://www.alphaxiv.org/abs/2609.25830)
  - NeuMark and NeuMark-Native. [2609.25719](https://www.alphaxiv.org/abs/2609.25719), [2610.05215](https://www.alphaxiv.org/abs/2610.05215)
  - Codec-internal latent watermarking. [2607.21132](https://www.alphaxiv.org/abs/2607.21132)
  - CRAW (Bar-Ilan/NVIDIA). [2609.03107](https://www.alphaxiv.org/abs/2609.03107)
  - MARC for autoregressive audio. [2610.11488](https://www.alphaxiv.org/abs/2610.11488)
  - Cross-codec robustness study (Aalto/NII). [2611.04716](https://www.alphaxiv.org/abs/2611.04716)
  
  All abstract-level only.
- **Soft-binding benchmark (audio):**
  - AudioSeal (16-bit, no error correction) returned the exact key for 24% of attacked queries; Chromaprint identified 67%; their union covered 71%.
  - Transformations included MP3/AAC/Opus, telephone band, noise/babble, reverb, pitch/tempo shifts, excerpts, and **re-record**.
  - Video Seal's 16-bit payload space and AudioSeal's limited bit space mean the blind detector must carry the decision. "With 16 bits, even an exact match leaves a chance of 1.5×10^−5 per key."
  
  — [arXiv 2610.04151, Table 19, §7](https://arxiv.org/abs/2610.04151)
- **SynthID-Audio deployment scale.** Google states SynthID has watermarked "240,000 years of audio content". **[secondary: as reported by MIXED quoting Google's Oct 7, 2026 post]** — [MIXED](https://mixed-news.com/en/google-synthid-detector-worldwide-apple-ai-content-comes-soon/)
- OpenAI added SynthID watermarking to supported audio on July 31, 2026, and its verification tool now checks audio. — [OpenAI, "Advancing content provenance"](https://openai.com/index/advancing-content-provenance)

### Inferences
- For audio, the AGD should weight **fingerprints and passive deepfake detection** at least as highly as watermark checks. Watermark absence after any codec or enhancement chain is nearly uninformative.
- Re-recording (over-the-air) is part of the soft-binding benchmark, but I found no per-method TPR for re-record in isolation. Treat watermark survival through re-recording as unproven.

### Gaps
- No independent robustness study of SynthID-Audio was found, because the detector is closed. Its behaviour under speech enhancement and codec resynthesis is unknown.
- I did not find a 2026 head-to-head of AudioSeal vs WavMark specifically under over-the-air re-recording with numbers.

---

## 5. Video watermarking: Video Seal, SynthID-Video, and robustness

### Takeaway
- **Video Seal** (Meta, Dec 2024) is open source (MIT, 256-bit, frame-level embedding with temporal propagation). Meta acknowledges it degrades under heavy compression or significant edits.
- In a 2026 open benchmark, expected-key Video Seal verification succeeded on 92% of attacked video copies, outperforming every open video fingerprint. Pixel Seal (Dec 2025) was the best-balanced open image/video watermark.
- **SynthID** marks Google's video (Veo). Its detector became public via the SynthID Detector portal in Oct 2026, but no independent robustness numbers exist.
- In-generation video watermarks (VideoShield, VideoMark) are removed by MarkNull to about 50% bit accuracy.

### Cited Findings
- Video Seal: "Open and Efficient Video Watermarking" (Fernandez, Elsahar, Yalniz, Mourachko; Meta, Dec 12, 2024). Released checkpoints: VideoSeal-0.0 with 96-bit payloads and VideoSeal-1.0 with 256-bit payloads. — [arXiv 2412.09492](https://arxiv.org/abs/2412.09492); [SynthID-Image paper §8](https://arxiv.org/abs/2510.09263)
- Meta stated Video Seal "does have limitations, especially in cases of heavy compression or significant edits," where the watermark "may be altered or lost altogether"; it is meant to be embedded into AI video generators. **[secondary, TechCrunch/press summaries]** — [TechCrunch](https://techcrunch.com/?p=2930018); [Meta AI publication page](https://ai.meta.com/research/publications/video-seal-open-and-efficient-video-watermarking)
- **Soft-binding benchmark (video).** Six 1080p Xiph clips, 25 transformations including H.264 CRF 28/35, H.265, resize, crop, PiP, frame-rate change, speed, excerpt/insert, and screen recording.
  - Video Seal expected-key verification succeeded on 0.92 of attacked copies, versus 0.54–0.64 for ISCC Video, TMK+PDQF, vPDQ and SSCD-frames fingerprints.
  - Caveat: exact *unique key recovery* from never-registered content matched 0.00%, so expected-key verification establishes presence, not registry identity.
  - PixelSeal at strength 0.4 was the best-balanced video watermark.
  
  — [arXiv 2610.04151](https://arxiv.org/abs/2610.04151)
- WARP's attack heatmaps also include VideoSeal and PixelSeal as image watermarks. Both sit mid-to-high in robustness under routine distortions but are vulnerable to regeneration, like other post-hoc methods. — [arXiv 2609.40031](https://arxiv.org/abs/2609.40031)
- Pixel Seal (Meta, Dec 2025) uses adversarial-only training for invisible image *and video* watermarking. — [arXiv 2512.16874](https://arxiv.org/abs/2512.16874) (abstract)
- **Attacks on video watermarks.** MarkNull reduced VideoShield bit accuracy from 100% to 47.12% and VideoMark from 100% to 50.30% (text-to-video-ms-1.7b, 16 frames). Bit accuracy far *below* 50% (e.g., NPA at 17%) indicates bit inversion, which defenders can partially undo by flipping bits. — [arXiv 2608.10166, Table 5](https://arxiv.org/abs/2608.10166)
- Codec-robust video watermarking with generative priors (COVER, NUS, Sept 2026). [arXiv 2609.26236](https://www.alphaxiv.org/abs/2609.26236), abstract only.
- **SynthID video.** Google reports watermarking "over 180 billion images and videos" since 2023. The SynthID Detector portal checks image, video and audio. **[secondary, MIXED quoting Google]** — [MIXED](https://mixed-news.com/en/google-synthid-detector-worldwide-apple-ai-content-comes-soon/)

### Inferences
- Video provides more redundancy (many frames), so watermark verification is relatively strong against benign platform processing. It remains vulnerable to frame-wise regeneration by open models. The AGD should aggregate per-frame evidence with a calibrated temporal test and use expected-key verification where the key is known.

### Gaps
- No independent numbers were found for SynthID-Video robustness, or for whether Meta deploys Video Seal in Meta AI video products. The search found only an image "Content Seal" preview (see Section 7).

---

## 6. Watermarking open-weight models: in-weight watermarks, watermark distillation, radioactivity, detecting distilled models (Watermark Basins), fingerprinting

### Takeaway
Decoding-time watermarks are meaningless for open weights, because users control sampling. In-weight approaches exist: watermark distillation (KGW-D/KTH-D), GaussMark, "Unremovable" bias-layer edits, MarkTune, and OpenStamp.
- The ETH Zurich durability study (Feb 2025) found **no in-weight LLM watermark is durable**. All survive 4/8-bit quantization and ≤50% pruning, but 500 steps of broad-domain full fine-tuning drop TPR@5%FPR to 0.09–0.48.
- *Radioactivity* is the complementary idea: watermarked outputs leave detectable traces in students trained on them. Meta's **Watermark Basins** (Oct 2026) detects distilled students black-box via gradient geometry: 79% TPR at 0.1% FPR (n-gram=1), versus 29% for the token-level baseline. It survives quantization, pruning and RL post-training.
- For open diffusion models, Stable Signature-style VAE fine-tuning and initial-noise schemes exist but are removable (Section 3).
- Model fingerprinting (weight-level spectral fingerprints, semantic black-box fingerprints) is an active 2026 area for attributing *models*, not content.

### Cited Findings
- **The requirement and the durability failure.** "No method is truly durable." Model: Llama2-7B; metric: TPR@5%FPR; methods: KGW-D, KTH-D, Unremovable, GaussMark, KGW-D+CTV.
  - Quantization (GPTQ/INT8/HQQ/NF4, 4–8 bit): KGW-D 0.98–0.99, GaussMark 0.95–0.99. Durable.
  - Pruning to ρ=0.5: largely durable.
  - SLERP merge with the base model at t=0.5: KGW-D 0.50, KTH-D 0.15, Unremovable 0.93, GaussMark 0.68. At t=0.9, all are ≤0.35.
  - Full fine-tuning on OpenWebText for 500 steps: KGW-D 0.35, KTH-D 0.09, Unremovable 0.24, GaussMark 0.48. After 2500 steps: 0.22 / 0.10 / 0.23 / 0.29.
  - Watermarks also "do not transfer to new domains" after task fine-tuning.
  - Scaling distillation to about 9B tokens on GPT-2 helps (TPR@1% of 0.89 after 500 OWT steps, versus 0.74 for the standard version) but remains insufficient against prolonged fine-tuning.
  
  — [Gloaguen, Jovanović, Staab, Vechev, arXiv 2502.10525](https://arxiv.org/abs/2502.10525)
- Watermark distillation (Gu et al., 2024) imprints a decoding-time watermark into weights, either by fine-tuning on watermarked samples or by KL-matching to the watermarked teacher. The same detector then works on the student. — [arXiv 2502.10525 §4](https://arxiv.org/abs/2502.10525)
- **Newer in-weight and OSM work** (abstract-level):
  - GaussMark (MIT, Jan 2025; structural weight-noise watermark). [2501.13941](https://www.alphaxiv.org/abs/2501.13941)
  - MarkTune (Dec 2025; better quality–detectability trade-off for model-embedded watermarks). [2512.04044](https://www.alphaxiv.org/abs/2512.04044)
  - OpenStamp (IISc/CMU, Aug 2026). [2608.27899](https://www.alphaxiv.org/abs/2608.27899)
  - Making OSM watermarks durable against merging (ETH, 2026). [2607.20435](https://www.alphaxiv.org/abs/2607.20435)
  - MoE-specific watermarks. [2608.29151](https://www.alphaxiv.org/abs/2608.29151), [2611.23838](https://www.alphaxiv.org/abs/2611.23838)
  - Exact bounds on watermark evidence under open-weight modification. [2611.21702](https://www.alphaxiv.org/abs/2611.21702)
  - "Fingerprinting via watermark distillation requires rethinking watermark teachers." [2610.04169](https://www.alphaxiv.org/abs/2610.04169)
  - OpenMarkX platform. [2510.23891](https://www.alphaxiv.org/abs/2510.23891)
- **Watermark Basins (Chang, Elsahar, Sander, Fernandez et al.; FAIR / Meta Superintelligence Labs; arXiv 2610.37266, Oct 27, 2026).**
  - Mechanism: "during fine-tuning, watermarked teacher traces embed a distinct, key-specific geometric signal in parameter space that lies orthogonal to the ordinary task-specific fine-tuning subspace."
  - WM-Basin queries the suspect model's API (no weights or logits). It maps generated text to gradients using a fixed clean probe model, projects out task directions, and tests alignment with the key-induced basin using a rank test against decoy keys.
  - Results: across students of 135M–8.2B parameters distilled on math reasoning, at 0.1% FPR, WM-Basin detects 79% of distilled models at n-gram=1 and 45% at n-gram=3. The state-of-the-art token-level baseline gets 29% and 1.3%.
  - It survives quantization, pruning, and RL post-training. It is evaluated across 4 teachers, 6 student families, and 4 watermark schemes, including KGW and SynthID.
  - Lowering the student's sampling temperature evades token-level detection but not the gradient read.
  - Limits: it is in-domain only. A hit says which domain carries the watermark, and a low score elsewhere "means nothing was found there, not that the model is clean". Continued SFT on clean data can suppress the text-level signal while an open-weight probe still recovers it.
  - Uses about 1M tokens per suspect.
  
  — [arXiv 2610.37266](https://arxiv.org/abs/2610.37266)
- **Radioactivity foundation.** Sander et al. (NeurIPS 2024) showed watermarked text makes language models trained on it "radioactive", detectable with calibrated p-values, building on image "radioactive data" (Sablayrolles et al.). — [arXiv 2610.37266 related work](https://arxiv.org/abs/2610.37266)
- TextSeal's open-model radioactivity test teacher-forces the watermarked traces through the student and scores its top-1 predictions with the PRF, deduplicated. Student: Qwen2.5-3B; teacher: DeepSeek-R1-Distill-Qwen-14B. Entropy-aware scoring improved detection power over uniform scoring "by more than 25 orders of magnitude". — [arXiv 2605.12456](https://arxiv.org/abs/2605.12456)
- Distillation context: API-based distillation is described as a current threat. The basins paper cites 2026 reports by Anthropic and Google Threat Intelligence on extraction via distributed querying and API resellers. — [arXiv 2610.37266 §4](https://arxiv.org/abs/2610.37266)
- **Model fingerprinting (2026, abstract-level):**
  - Weight-level, training-free spectral fingerprints. [2610.30626](https://www.alphaxiv.org/abs/2610.30626)
  - Recoverable semantic fingerprints for black-box verification. [2609.24084](https://www.alphaxiv.org/abs/2609.24084)
  - Multimodal LLM fingerprinting. [2609.20457](https://www.alphaxiv.org/abs/2609.20457)
  - LineageMark for derivation chains. [2606.17123](https://www.alphaxiv.org/abs/2606.17123)
  - SAME semantic watermark for open pretrained models. [2611.15771](https://www.alphaxiv.org/abs/2611.15771)

### Inferences
- For the AGD, **content produced by locally run open-weight models will usually carry no cooperative watermark**. Even an in-weight mark is removed by modest fine-tuning, and most open releases ship none. Passive detection must carry this case.
- Watermark Basins and radioactivity tests are **model-provenance** tools, not content detectors. They let a provider or auditor attribute a *suspect model* to a watermarked teacher. An AGD could expose them as an "is this model distilled from X?" service, but only the key holder can run them.

### Gaps
- I found no evidence that any major open-weight release (Llama, Qwen, DeepSeek, Gemma, Mistral, Wan) ships an in-weight text or image watermark by default in 2026. Not confirmed either way.
- No independent replication of Watermark Basins was found; it was published only five weeks before the research date.

---

## 7. Deployment status by vendor (2026) and public detector availability

### Takeaway
By December 2026 cooperative marking is widespread, driven by EU AI Act Art. 50(2) (applicable Aug 2, 2026, with a grace period to Dec 2, 2026 for systems already on the market) and China's mandatory labelling regime (since Sept 1, 2025).
- **Google:** SynthID across text, image, audio and video. Public detector portal for image, video and audio (not text) since Oct 7, 2026.
- **OpenAI:** adopted SynthID for images (May 2026) and audio (Jul 2026), plus C2PA. Text watermarking in the EU since Oct 2026. Preview verification tool plus API for its own content.
- **Anthropic:** SynthID-Text-based watermark on all Claude text worldwide, and C2PA on files. Detection API in private preview for eligible organizations only.
- **Meta:** open-sources the "Seal" family. Production status is less documented; an image "Content Seal" preview checker was reported.
- **Kling:** states it uses invisible watermark plus metadata and offers a public detector.
- Midjourney, Microsoft production, ByteDance, Alibaba Qwen/Wan: insufficient primary evidence.

Text-watermark detection remains closed or vendor-gated everywhere. The only "public" detectors are for media.

### Cited Findings

**Regulation**
- The EU Commission published the final, voluntary **Code of Practice on marking and labelling AI-generated content** on 10 June 2026. Section 1 covers provider marking and detection (Art. 50(2)). Section 2 covers deployer labelling (Art. 50(4)). It endorses a multi-layer approach: signed metadata, imperceptible watermark, and where appropriate fingerprinting. **[secondary: law-firm summaries; Commission press release confirms the publication]** — [Commission news](https://digital-strategy.ec.europa.eu/en/news/commission-publishes-code-practice-marking-and-labelling-ai-generated-content); [Bird & Bird](https://www.twobirds.com/en/insights/2026/taking-the-eu-ai-act-to-practice-the-final-transparency-code-of-practice)
- About 190 organizations had signed by Aug 2, 2026, including OpenAI, Anthropic, Meta, Google and Microsoft. The Code "commits signatories to providing detection systems." Art. 50(7) lets the Commission make common marking and detection rules binding if the code proves inadequate. — [arXiv 2609.09604](https://arxiv.org/abs/2609.09604)
- The Digital Omnibus on AI (in force July 27, 2026) postponed Art. 50(2) marking to **Dec 2, 2026** for systems placed on the market before Aug 2, 2026. — [arXiv 2610.04151 §2.1](https://arxiv.org/abs/2610.04151)
- **China:** the CAC-led Labelling Measures and mandatory national standard GB 45438-2025 took effect Sept 1, 2025. Providers must add explicit (visible) labels and implicit labels in file metadata, including the nature of the AIGC, the provider's name or code, and a content ID. Platforms must check for implicit labels and label accordingly, including "possibly AI-generated" content. **[secondary: law-firm notes and Caixin]** — [Loeb & Loeb](https://loeb.com/en/insights/publications/2025/03/chinas-ai-labeling-measures-and-mandatory-national-standards-take-effect-september-1); [Caixin](https://www.caixinglobal.com/2025-09-03/china-enforces-ai-content-labeling-rules-to-curb-misuse-102358308.html); [HSF Kramer](https://www.hsfkramer.com/notes/tmt/2025-posts/China-Releases-Laws-to-Mandate-Labelling-of-AIGC)

**Google**
- SynthID-Text has been in Gemini since 2024. — [arXiv 2609.09604](https://arxiv.org/abs/2609.09604)
- SynthID-Image watermarks all Google AI imagery; over 10B images and frames as of Oct 2025. — [arXiv 2510.09263](https://arxiv.org/abs/2510.09263)
- **SynthID Detector portal** (synthid.com) opened to everyone, globally, in English, on Oct 7, 2026 (Pushmeet Kohli post).
  - Checks **image, video and audio** files.
  - Reads Google's marks plus partners' (OpenAI, NVIDIA, Kakao), with Apple "soon".
  - Google cites "over 180 billion images and videos, along with 240,000 years of audio" watermarked.
  - Built-in checks in Search, the Gemini app and Chrome handle ">1 million requests daily".
  - No API or text detection was mentioned.
  
  **[secondary: MIXED, quoting Google's post; Google's post itself was not fetched]** — [MIXED](https://mixed-news.com/en/google-synthid-detector-worldwide-apple-ai-content-comes-soon/); [ppc.land](https://ppc.land/googles-synthid-detector-gains-public-access-and-covers-4-companies/)
- Some outlets report sign-in via a Google, Apple or OpenAI account and 24-hour retention of file signatures for quotas. **[unverified]** — [layer3labs guide](https://www.layer3labs.io/guides/synthid-explained)
- The Gemini app supports SynthID checking of images (MarkNull used "Google's Gemini (fast mode) verification procedure"). — [arXiv 2608.10166 §7.3](https://arxiv.org/abs/2608.10166)

**OpenAI**
- May 19, 2026: adds SynthID watermarking, "starting with images generated through ChatGPT, Codex, or the OpenAI API". C2PA has been on DALL·E 3, ImageGen and Sora since 2024, and OpenAI is a C2PA Conforming Generator Product.
- "Previewing a public verification tool" (openai.com/verify), which is "limited to content generated by OpenAI".
- July 31, 2026: SynthID on supported audio; the verification tool covers audio; **API access for verification** introduced.
- Oct 5, 2026: "expanding this work to text in the EU, to comply with the EU AI Act" (no technical details).
- Sora: OpenAI mentions only earlier *visible* watermarks.

— [OpenAI, "Advancing content provenance"](https://openai.com/index/advancing-content-provenance)

An aggregator claims SynthID is in Sora outputs. This contradicts OpenAI's own wording. — [AI Weekly](https://aiweekly.co/alerts/openai-adds-synthid-watermarks-to-all-generated-images)

OpenAI in 2024 had built a text watermark and withheld it, citing false-positive and non-native-speaker concerns. — [arXiv 2609.09604](https://arxiv.org/abs/2609.09604)

**Anthropic**
- Published Aug 14, 2026; updated Sep 1, 2026.
- "Future Claude models will generate text that contains a watermark." The method is "a version of the SynthID-Text approach from Google DeepMind". It adds no characters or tokens.
- Translations are watermarked. Code is watermarked only where choices are arbitrary.
- Files and images (.png/.jpg/.svg) get **C2PA** credentials, not watermarks.
- Models launched before Aug 2 get the watermark "over the coming months".
- It applies globally.
- **Detection API in private preview** for organizations eligible under EU law (regulators, law enforcement, media, fact-checkers, researchers, educators, EU civil society) and select enterprises. No public detector.
- Each developer uses its own keys, and no cross-provider interoperability is described.

— [Anthropic news](https://www.anthropic.com/news/claude-text-watermark)

Sonnet 4.6 outputs may not reliably carry the mark with non-default temperature, top_p or top_k. **[secondary, news summaries of Anthropic's support page]** — [TechCrunch](https://techcrunch.com/2026/08/11/anthropic-says-it-will-watermark-text-generated-by-its-ai-models/); [support.claude.com](https://support.claude.com/en/articles/16266773-how-claude-m)

**Meta**
- Open-sourced AudioSeal (2024), Video Seal (Dec 2024), WAM (2024), Pixel Seal (Dec 2025), and TextSeal (2026, code github.com/facebookresearch/textseal), all MIT-licensed. — [arXiv 2412.09492](https://arxiv.org/abs/2412.09492); [arXiv 2610.04151 Table 1](https://arxiv.org/abs/2610.04151); [arXiv 2610.12106](https://arxiv.org/abs/2610.12106)
- As of Oct 2025, Google DeepMind described Meta as pursuing invisible watermarking "but no concrete public-facing verification system yet". — [arXiv 2510.09263 §9](https://arxiv.org/abs/2510.09263)
- Engadget reports a preview tool checking for a "Content Seal" watermark: "A positive result means that the image was generated or edited using the Meta AI app or meta.ai." **[secondary; article date not established]** — [Engadget](https://www.engadget.com/2210223/meta-built-an-ai-detection-tool-to-id-images-and-video-created-with-its-new-models/)

**Microsoft**
- Open-sourced the InvisMark image watermark (github.com/microsoft/InvisMark). — [arXiv 2510.09263 §9](https://arxiv.org/abs/2510.09263)
- Signatory of the EU Code. — [arXiv 2609.09604](https://arxiv.org/abs/2609.09604)
- No production deployment or public detector details were found in this session.

**Kling (Kuaishou)**
- Kling documentation reportedly states that an imperceptible watermark and metadata are embedded in images and videos, "traceable through compression, editing, and resharing", with a public detector at kling.ai/detection. **[secondary: search-result summary; direct fetch of kling.ai/docs/ai-content-detection returned only navigation]** — [Kling docs](https://kling.ai/docs/ai-content-detection)

**ByteDance (Seedance)**
- SCMP reports ByteDance "bolsters Seedance 2.0 watermarking, IP safeguards ahead of global roll-out". ChinaTalk notes promotion of watermark-free downloads in parts of the ecosystem. **[headline/secondary only; details not verified]** — [SCMP](https://www.scmp.com/tech/policy/article/3348290/bytedance-bolsters-seedance-20-watermarking-ip-safeguards-ahead-global-roll-out); [ChinaTalk](https://www.chinatalk.media/p/seedance-kling-and-the-chinese-ai)

**Alibaba Qwen/Wan, Midjourney**
- No primary vendor statement was found on watermarking or a detector. — (search; see Gaps)

**Other partner adopters of SynthID**
- NVIDIA and Kakao, per the SynthID Detector portal reporting. — [MIXED](https://mixed-news.com/en/google-synthid-detector-worldwide-apple-ai-content-comes-soon/)
- Resemble AI's Perth watermark is deployed by default in Chatterbox TTS. — [arXiv 2609.29040](https://arxiv.org/abs/2609.29040)

**Detector availability matrix (for AGD integration, as of 2026-12-01)**

| Provider / scheme | Modalities marked | Detector access | Integrable now? |
|---|---|---|---|
| Google SynthID (Gemini, Imagen, Veo, Lyria) | text, image, video, audio | Portal (synthid.com) for image/video/audio, public with sign-in; no text; no documented public API **[secondary]** | Manual/portal only; no programmatic text |
| SynthID partners (OpenAI, NVIDIA, Kakao) | image (+ audio for OpenAI) | Read by the SynthID portal **[secondary]** | Via portal |
| OpenAI | image, audio (SynthID + C2PA); text (EU, Oct 2026) | openai.com/verify preview (own content); API introduced Jul 31, 2026 | Possibly via API (terms not documented) |
| Anthropic Claude | text (SynthID-Text variant); files via C2PA | Private-preview detection API for eligible orgs | Only if accepted to the preview; C2PA readable by any C2PA tool |
| Meta (Meta AI) | image "Content Seal" (reported) | Preview checker **[secondary]** | Unclear |
| Open models: TrustMark, WAM, Video Seal, PixelSeal, ChunkySeal, AudioSeal, WavMark, InvisMark, Stable Signature, TextSeal, SynthID-Text (HF) | per method | Open source (mostly MIT) | Yes, but only detects content marked with those models and keys |
| Kling | image, video | kling.ai/detection public detector **[secondary]** | Possibly (web) |
| China GB 45438 implicit labels | all (metadata) | Readable metadata fields | Yes, metadata parser; stripped by re-encoding |
| C2PA Content Credentials | image/video/audio/docs | Open spec, open SDKs | Yes |

### Inferences
- The AGD can integrate today:
  - C2PA verification (OpenAI, Anthropic files, Adobe, many cameras).
  - China GB 45438 metadata labels.
  - Open-source watermark decoders for content marked by open models.
  - Vendor portals and APIs where terms allow (OpenAI verify API, SynthID portal for manual checks, Anthropic preview for eligible organizations).
- Text-watermark evidence for Gemini, Claude and OpenAI text is **not** independently verifiable by a third-party AGD as of Dec 2026. The AGD must use vendor APIs or treat the text-watermark pillar as unavailable.
- "SynthID as a de facto cross-vendor standard" is emerging for media: OpenAI, NVIDIA and Kakao embed it, and Anthropic uses a SynthID-Text variant. That makes Google's detector a natural single integration point for media, but it is not an open standard.

### Gaps
- Midjourney, Microsoft (Copilot/Designer/MAI-Image), ByteDance (Doubao/Seedream/Seedance/Jimeng), Alibaba (Qwen/Wan), xAI, and Mistral: no primary sources found on invisible watermark use or detectors. The China-market products are presumably bound by GB 45438 explicit and implicit labels, but production compliance details were not verified.
- No documentation was found for the SynthID portal's quotas, error rates, or any public API.
- Details of OpenAI's EU text watermark (scheme, detector access) are unknown. The New Stack article returned HTTP 403.

---

## 8. Proposals for a universal / interoperable watermark-detection layer

### Takeaway
No universal watermark detector exists, and fragmentation is structural. Each provider uses its own scheme and secret keys. Token-level detectors are tokenizer-bound, and semantic detectors are embedding-bound. C2PA covers media metadata but "do[es] not apply to plain text". 2026 proposals converge on five ideas:
1. A **common detection interface/API**: submit text or media, receive a calibrated score at a stated error rate from each provider's detector. The EU Code of Practice is the venue to specify it.
2. **Split-key public/private watermarks**, where a public half enables third-party detection and a private half catches forgery (Meta).
3. **Shared-spec, tokenizer-independent watermarks**, with one public spec and key across models (ByteMark).
4. **C2PA soft bindings**, where a watermark or fingerprint resolves a stripped manifest. C2PA's soft-binding list had 53 algorithms (44 watermarks, 9 fingerprints) as of Sept 2026.
5. **Layered marking**: metadata + watermark + fingerprint, as endorsed by the EU Code.

Independent audit and evaluation protocols are flagged as the missing institution.

### Cited Findings
- "Regulations increasingly require AI-generated content to be watermarked… yet detection remains closed and fragmented, as most providers keep their detectors secret… Cross-industry efforts like C2PA for multimedia do not apply to plain text. Instead, if a provider released part of its detector publicly, any other platform could integrate it… enabling interoperability." Split-key method: "releasing half of the watermark enables transparency and interoperability, and tampering with the released half stays detectable. This bounds the provider's liability and questions the need to keep detectors fully private." — [Milis et al., arXiv 2610.12106](https://arxiv.org/abs/2610.12106)
- ByteMark motivation: "even if all providers adopted the same watermarking method, differences in these representations would leave their watermarks incompatible, and the text alone does not reveal which representation produced it." It proposes one public byte-level specification and key so that "a single detector verifies the text from the text and key alone." It cites the EU AI Act Art. 50 requirement that outputs be "marked in a machine-readable format and detectable as artificially generated". — [arXiv 2610.14427](https://arxiv.org/abs/2610.14427)
- **Five requirements for verifiable watermarking** (Nemecek et al.):
  1. Release of matched watermark-on/off outputs.
  2. Configuration disclosure.
  3. Accredited audits (key management, detector calibration).
  4. A shared evaluation protocol with disaggregated reporting by language and content type.
  5. **Interoperable detection**: "A common way to submit a text and receive a scored answer at stated error rates from each provider's detector is the precondition for checking text that has passed through more than one model… The Code of Practice… is the venue in a position to specify the interface."
  
  The spec should also cover consistency between the text watermark and the signed C2PA metadata under editing. NIST's 2024 synthetic-content transparency guidance (NIST AI 100-4) exists, but "neither route has yet produced a protocol specific enough to run." — [arXiv 2609.09604 §VI](https://arxiv.org/abs/2609.09604)
- **C2PA soft bindings.** C2PA spec 2.4 defines soft bindings (watermark or fingerprint) and a Soft Binding Resolution API for recovering stripped manifests. The soft-binding algorithm list held 53 entries (44 watermarks, 9 fingerprints) at commit 5c864efb (Sept 16, 2026). ISCC (ISO 24138) is the only open multimodal fingerprint on the list.
- **Recommendations from the soft-binding benchmark:**
  - Use a layered design with a different lead family per modality: watermark plus fingerprint for images (69% union coverage), fingerprints for audio, watermark for video.
  - Always check expected payload or registry key to control FPR.
  - Fingerprint the *published* (watermarked) asset: embedding moved ISCC codes past threshold for 62% of images.
  - Pin colour conversion, because x86 vs ARM YUV→RGB changed watermark bits.
  - "Neither family is a security boundary".
  
  — [arXiv 2610.04151](https://arxiv.org/abs/2610.04151)
- The EU Code of Practice's multi-layered approach (signed metadata + imperceptible watermark + fingerprinting/other detection where appropriate). **[secondary]** — [Bird & Bird](https://www.twobirds.com/en/insights/2026/taking-the-eu-ai-act-to-practice-the-final-transparency-code-of-practice); [legalithm](https://www.legalithm.com/en/blog/eu-code-of-practice-marking-labelling-ai-content)
- Google positions SynthID as part of "an ecosystem of tools, including C2PA, that are adopted by all major players". It also says watermarking "in itself does not solve the provenance problem" and that fractional (partial) watermark handling and larger payloads will be needed. — [arXiv 2510.09263 §10](https://arxiv.org/abs/2510.09263)
- **De facto convergence:** the SynthID Detector portal reads OpenAI, NVIDIA and Kakao SynthID marks, with Apple "soon". **[secondary]** — [MIXED](https://mixed-news.com/en/google-synthid-detector-worldwide-apple-ai-content-comes-soon/)
- **Toolkits:** MarkLLM (open-source LLM watermark toolkit, EMNLP 2024 demo), MarkMyWords (SaTML 2025), and WaterBench (ACL 2024) are cited as standard evaluation tooling. — [arXiv 2609.09604 refs [40]–[42]](https://arxiv.org/abs/2609.09604)
- UniMark ("AIGC Identification Toolkit", Dec 2025) was found in search, apparently aimed at Chinese labelling. — [arXiv 2512.12324](https://arxiv.org/abs/2512.12324) (not read)

### Inferences
- **Recommended AGD architecture for the watermark pillar:** a *verifier-registry/router* with these stages.
  1. Parse C2PA manifests and China GB 45438 implicit-label metadata.
  2. Run open-source decoders (TrustMark, WAM, PixelSeal/Video Seal/ChunkySeal, AudioSeal, WavMark, InvisMark, Stable Signature) with expected-payload checks.
  3. Fan out to vendor verification APIs or portals (OpenAI verify API; Anthropic preview API; SynthID portal or any future API) through a normalized "score + calibrated FPR" schema, which is essentially the interface Nemecek et al. call for.
  4. For text, run any public-key/split-key or ByteMark-style detectors as they appear, plus SPOT/SACT-style localization and proportion bounds where token-level pivots are available.
  5. Use fingerprint registry lookup as a fallback soft binding.
- Combine watermark results with other pillars asymmetrically:
  - **Strong** positive evidence (low FPR, but beware spoofing for KGW-family text and TrustMark's blind-decoder false positives).
  - **Weak** negative evidence (removable by regeneration, paraphrase, speech enhancement, fine-tuning of open weights).

### Gaps
- I found no evidence of a standardized cross-vendor watermark-detection API being specified or launched under the EU Code of Practice as of Dec 2026.
- I did not verify the Code's exact detection-interface obligations from the primary text; summaries come from law firms.
- No IETF, ISO or ITU watermark-interoperability standard for text was found in this session.
