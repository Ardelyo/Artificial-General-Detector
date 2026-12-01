# Theoretical Limits of AI-Content Detection, and the Routes Around Them

Scope note: Compiled 2026-12-01. Primary sources were read in full text via alphaXiv (marked **[FT]** = read in full text, with the formulas copied from the paper). Sources seen only as an abstract or search snippet are marked **[ABS]**. Sources cited from memory, or only as a reference inside another paper, are marked **[REF/UNVERIFIED]**. Notation: m or P1 = machine distribution; h or P0 = human distribution; TV = total variation distance; n = number of samples or tokens.

---

## 1. What impossibility results exist, under what assumptions, and where do those assumptions fail?

### Takeaway
There are three families of impossibility results:
- **(a) Single-sample statistical indistinguishability.** Sadasivan et al.: AUROC ≤ ½ + TV − TV²/2.
- **(b) Strong-watermark removal.** Zhang et al., "Watermarks in the Sand": a quality oracle plus a mixing perturbation oracle defeats any watermark. A 2025–26 coding-theoretic sharpening puts the threshold at a 1 − 1/q symbol-corruption rate.
- **(c) Contamination and adaptive-paraphrase limits from 2026.** These include an exact Huber-contamination boundary and finite-sample convergence of human-guided paraphrasing toward a target human's distribution.

Every one of these results needs at least one of the following: one sample, a small per-sample TV, an attacker with a quality oracle and enough compute to mix, or contamination above a threshold set by source separation. None of them rules out multi-sample, provenance-based, or keyed detection below those thresholds.

### Cited Findings

**(a) Sadasivan et al. 2023: TV bound (single sample)**
- Le Cam's lemma gives Type-I + Type-II error ≥ 1 − TV(m,h) for any detector and threshold. Equivalently TPR_γ ≤ min{FPR_γ + TV(m,h), 1}. Integrating over FPR gives Sadasivan's AUROC ≤ ½ + TV − TV²/2. The bound is tight: the likelihood-ratio (Neyman–Pearson) detector attains it. — [Chakraborty et al., "On the Possibilities of AI-Generated Text Detection", UMD, arXiv:2304.04736, ICML 2024 position paper] **[FT]**
- Original source: Sadasivan, Kumar, Balasubramanian, Wang, Feizi, "Can AI-Generated Text be Reliably Detected?", arXiv:2303.11156 (2023). It also introduced recursive-paraphrasing evasion and spoofing attacks on watermarks. — cited in [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) and [arXiv:2608.26797](https://arxiv.org/abs/2608.26797) **[REF; the bound was verified through Chakraborty's restatement]**. A 2026 paper cites a "Sadasivan et al., 2025" version (likely the journal version) — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[venue UNVERIFIED]**.
- Key assumption: the detector sees **one** sample s drawn from m or h. Chakraborty et al. call the impossibility conclusion "too conservative for detection in practical scenarios", for example when classifying an account from its many posts. — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- Empirical check of how loose the single-sample view is: on IMDb, the word-level best-detector AUROC from TV is 0.585. Paragraph-level real detectors reach test AUROC > 0.8 (random forest / MLP ≈ 0.90). On Fake News, word-level TV = 0.102 implies a best AUROC of 59.73%, while paragraph-level detectors reach ≈ 90% AUROC. — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**

**(b) Zhang, Edelman, Francati, Venturi, Ateniese, Barak, "Watermarks in the Sand: Impossibility of Strong Watermarking for Generative Models" (Harvard / GMU / Sapienza), arXiv:2311.04378, ICML 2024**
- Definitions. A **strong** watermark is one that a computationally bounded attacker cannot remove without significant quality degradation. A **weak** watermark resists only a specified transformation set, for example edit distance or ℓ1-close changes. The impossibility covers secret-key schemes too. — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**
- Assumptions:
  1. **Quality oracle**: the attacker can compute Q(x,y) ∈ [0,1], "up to the quality level of the outputs produced by M".
  2. **Perturbation oracle**: P is ε_pert-preserving, Pr[Q(x,P(x,y)) ≥ Q(x,y)] ≥ ε_pert, and the random walk on the q-quality graph G_x^{≥q} is **irreducible and aperiodic** (it mixes).

  — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**
- Theorem 6 (formal). The universal adversary ε-breaks the scheme with ε = (1 − v/100)(1 − ε_pos)(1 − ε_dist)(1 − Σ_{k=0}^{t−t_err−1} C(t,k) ε_pert^k (1−ε_pert)^{t−k}), using t = max_{x,q} t_{x,q} + t_err queries. Here t_{x,q} = ω( (1/(1−|α_2|)) · log(1/(π_min ε_dist)) ), the spectral-gap mixing time. The advantage approaches 1 − ε_pos, the watermark's false-positive rate. Intuition: the walk's stationary distribution is independent of the key, so the final output is flagged only at the FPR. — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**
- Stated failure modes of the assumptions, from the authors:
  - Zero-entropy prompts (unique correct answer) admit no perturbation oracle, but they also admit no watermark.
  - Mixing time may be large. The authors concede "our specific attack is not very efficient".
  - Quality oracles for audio and video were weaker at the time.

  — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**
- Empirical results: removed the KGW (Kirchenbauer et al. 2023), Kuditipudi et al. 2023 and Zhao et al. 2023 text watermarks from Llama2-7B, using a T5-XL perturbation oracle and a RoBERTa / DeBERTa reward-model quality oracle. It also attacked image watermarks (SDXL, with an SD-2 perturbation oracle and an HPSv2 quality oracle). — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**
- The authors also note: "it is crucial to verify the data's source rather than to confirm whether AI generated it", which points toward provenance. — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**

**(b′) Coding-theoretic sharpening: Francati, Goonatilake, Pawar, Venturi, Ateniese, "The Coding Limits of Robust Watermarking for Generative Models", arXiv:2509.10577 (v3 May 2026)**
- Unconditional limit for "zero-bit tamper-detection codes", which every sound and robust watermark induces (Thm 2). For alphabet size q there is a critical independent-corruption rate **α\* = 1 − 1/q**. Above (1 − 1/q)(1 + δ), no scheme can be both sound and tamper-detecting. In the binary case, **no cryptographic watermark survives more than 50% of encoded bits being modified**. — [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**
- Even under weakened "constant-bounded soundness" c, tamper-detection error is ≥ (1 − c)(1 − exp(−δ²(1−1/q)n/3)) → 1 − c. — [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**
- The bound is tight: an information-theoretic construction (decode by Hamming distance to the key) achieves soundness and tamper detection for any α < (1 − 1/q). The authors state this shows Christ–Gunn PRC robustness (α < (1−δ)/2) is optimal in the independent-error model. — [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**
- Practical attack: one crop-and-resize of a Gunn–Zhao–Song (ICLR 2025) PRC image watermark flipped **48.07%** of latent signs. Belief-propagation decoding then failed (48.96% error) with the image visually intact. Crop+pad gave ≈ 16.7% flips and down/up-scaling ≈ 12.1%. — [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**

**(c) 2026 updates**
- **Contamination impossibility** (Li, Chakraborty, Tewari, U. Michigan, "Robust Detection of LLM-Generated Text under Contamination", arXiv:2609.29935, Sept 2026). Human text is modelled as a compact class of order-K Markov kernels 𝒫₀. Machine text is P₁ under history-dependent Huber contamination, X_i | F_{i−1} ~ (1−ε)P₁(·|S_{i−1}) + εB_i(·|F_{i−1}). Define the clean separation D₀ := min_{P₀∈𝒫₀} max_{s, x∈A(s)} log[p₁(x|s)/p₀(x|s)]. **Thm 3.1(1): if D₀ ≤ −log(1−ε), then α_n + β_n ≥ 1 for every test and every n.** Contamination can then reproduce an admissible human source exactly, and the robust Stein exponent E^rb = 0. The equivalent edit-rate threshold is 1 − e^{−D₀}. — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**
  - Assumptions: common support (2.1) and a strongly connected, aperiodic history graph (2.2). The results are asymptotic and finite-state, and "the text lengths needed for reliable detection" are unresolved. — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**
- **Adaptive paraphrase toward a human target** (Ponde, Das, More, Gupta, Truth Audit Labs, "On the Indistinguishability of Human v/s AI Generated Text", arXiv:2608.26797, v2 Nov 2026). This is the adversarial counter to multi-sample detection. Repeated quality- and semantics-constrained rewriting is a reversible Markov chain on admissible paraphrases.
  - Thm 1: TV(P_k, π_β) ≤ ½ √(π_min⁻¹ − 1) · e^{−γ_β k}, where γ_β is the spectral gap. So k = O((1/γ) log(1/ε)) rewrites suffice.
  - Thm 3: TV(Q_{m,k}, P_H) ≤ M_k + (σB/2κ)√(2 log(2/δ)/m), where m is the number of human calibration texts.
  - Kernel-learning version: m = O((1+ℓ/(1−ρ))² (N + log(1/δ))/ε²).
  - Stricter acceptance (quality and semantic constraints) shrinks the gap: γ[O_τ] = τ·γ[1]. In the product case γ = 1/n, where n is the number of sentence positions.
  - Assumptions: finite admissible paraphrase space, fixed sentence order and boundaries, and every combination admissible.

  — [arXiv:2608.26797](https://arxiv.org/abs/2608.26797) **[FT]**
- Other 2026 framings seen only as abstracts:
  - "Who Wrote This? Turing, Total Variation, and the Mathematics of AI-Text Detection" (Dartmouth, arXiv:2609.13660) treats detection as inference about process from a finished text. **[ABS]**
  - "AI Detectors Fail Diverse Student Populations: A Mathematical Framing of Structural Detection Limits" (arXiv:2603.20254). **[ABS]**
  - "Watermarking: from Impossibility to Auditable Compliance" (CONICET, arXiv:2610.06317) addresses EU AI Act Art. 50(2). **[ABS]**

  — [2609.13660](https://www.alphaxiv.org/abs/2609.13660), [2603.20254](https://www.alphaxiv.org/abs/2603.20254), [2610.06317](https://www.alphaxiv.org/abs/2610.06317)

### Inferences
- **The low-FPR regime is worse than the AUROC headline suggests.** TPR ≤ FPR + TV pointwise. At an operational FPR of 1%, a single-item detector catches at most 1% + TV of machine items. For forensic or legal use (FPR ≤ 10⁻³), single-item detection requires TV close to 1. The AUROC bound understates how restrictive this is.
- **Where each assumption fails in practice:**
  - **Sadasivan:** (i) many deployments observe n ≫ 1 items (an account, a corpus, a long document); (ii) the TV of real, preference-optimized generators is not small (see Q4); (iii) the bound concerns unkeyed detection, and keyed or provenance signals change the hypothesis being tested.
  - **WiTS:** (i) the attacker needs a quality oracle at least as discerning as the generator's quality level, plus many queries (the mixing time can be large for long, constrained outputs, consistent with 2608.26797's γ = τ/n); (ii) the theorem defeats watermarks only, not provenance-of-human-capture (signed capture) or multi-sample statistical detection of the unwatermarked generator.
  - **Contamination:** detection survives whenever the edit rate ε < 1 − e^{−D₀}. The quantity to maximize is the worst-case per-token log-ratio separation D₀, not average TV.
- For an AGI-level generator, the WiTS assumption ("verification easier than generation") becomes **more** favourable to the attacker over time, as the authors themselves argue. Watermark-only strategies therefore should not be the backbone of an Artificial General Detector.

### Gaps
- Could not read Sadasivan et al.'s 2025 revised version, so any new theorems in it (for example a revised bound or spoofing formalization) are unverified.
- No sources found giving finite-sample (non-asymptotic) contamination boundaries; 2609.29935 explicitly leaves this open.
- No formal impossibility results found that are specific to images, audio or video beyond the WiTS image experiments and the 2509.10577 crop attack.

---

## 2. What possibility results exist (sample complexity, authorship level, contamination robustness)?

### Takeaway
Detection is information-theoretically possible whenever m ≠ h and one observes enough independent or weakly dependent evidence. TV between product distributions approaches 1 exponentially at the Chernoff-information rate. The sample cost is n = Ω((1/δ²) log(1/(1−ε))) for TV = δ and target AUROC ε. In 2026 this was extended to (i) an exact possibility boundary under adversarial Huber contamination, achieved by clipped likelihood-ratio tests with exponentially small worst-case miss rate, and (ii) clipping as a drop-in robustifier for existing zero-shot detectors.

### Cited Findings

**Chakraborty, Bedi, Zhu, An, Manocha, Huang (UMD), "On the Possibilities of AI-Generated Text Detection", arXiv:2304.04736 (ICML 2024 position track per the citation in 2609.29935)**
- n i.i.d. samples: test m^{⊗n} vs h^{⊗n}, so TPRⁿ_γ ≤ min{FPRⁿ_γ + TV(m^{⊗n}, h^{⊗n}), 1}.
- **TV(m^{⊗n}, h^{⊗n}) = 1 − exp(−n·I_c(m,h) + o(n))**, with Chernoff information I_c(m,h) = −log inf_{0≤α≤1} ∫ m^α h^{1−α} ds.
- Proposition 1: AUROC ≤ ½ + TV_n − TV_n²/2, which tends to 1 exponentially in n.

— [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- **Theorem 1 (i.i.d.)**: if TV(m,h) = δ > 0, AUROC ε requires n = Ω((1/δ²) log(1/(1−ε))). The explicit proof gives TV_n ≥ 1 − 2exp(−nδ²/2) and **n ≥ (1/δ²) log(2/(1−ε))**. "AI-generated text detection is possible for any δ > 0." — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- **Theorem 2 (non-i.i.d.)**: under the dependence model E[S_i | past] = ρ·mean(past) + (1−ρ)E[S_i], with L independent blocks of sizes c_j and dependence ρ_j: n = Ω((1/δ²) log(1/(1−ε)) + (1/δ)Σ(c_j−1)ρ_j + √((1/δ²) log(1/(1−ε)) · (1/δ)Σ(c_j−1)ρ_j)). Dependence (topic coherence) adds samples but does not destroy possibility. — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- Design remarks from the paper:
  - Watermarks "essentially increase the Chernoff information", which cuts the n required.
  - Perplexity-only detectors are biased against non-native writers (Liang et al. 2023).
  - Exact equality m = h is implausible given "the vast diversity within the human population".

  — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- Tightness and optimality: the likelihood-ratio detector D\*(S) = 1[m^{⊗n}(S) ≥ h^{⊗n}(S)] attains the bound (Neyman–Pearson). — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**

**Li, Chakraborty, Tewari (U. Michigan), "Robust Detection of LLM-Generated Text under Contamination", arXiv:2609.29935 (24 Sep 2026)**
- **Thm 3.1(2) (possibility)**: if D₀ > −log(1−ε), there exist tests A\*_n with worst-case α_n → 0 and worst-case β_n ≤ e^{−cn}, so the robust Stein exponent E^rb > 0. The test combines lower-clipped LLR token scores Z_{P₀}(x|s) = max{log[(1−ε)p₁(x|s)/p₀(x|s)], log c_{P₀}(s)} across representative human kernels. This is the classical Huber (1965) / Huber–Strassen (1973) censored-LRT idea extended to Markov text with a composite human class. — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**
- **Thm 4.1 (clipping existing detectors)**: take an additive score T_n(φ) = (1/n)Σφ(X_i|S_{i−1}) such as log-likelihood, rank, log-rank, LRR, entropy, entropy-gap or Binoculars. For ε in an interval (ε₋, ε₊):
  - the clipped score φ^{(a)} with a = φ_min + r is consistent (both worst-case errors → 0), with β ≤ exp(−nγ(a)²/(8(φ_max−a)²));
  - every raw test with α → 0 has β → 1.

  Clipping helps exactly when ε > ρ₀, the stationary human mass on clipped tokens. — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**
- Empirical results (TPR at 5% FPR):
  - Controlled study, 20% human-text replacement: clipping improves all 7 detectors. Binoculars gains +27 pp under random replacement.
  - RAID, rate-specific: Rank gains ≈ +16 to +26 pp; Binoculars raw 74.3 / 82.8 / 60.9% by edit-rate bin with small gains.
  - RAID, attack-specific: Rank +31.4 pp on case changes, LRR +9.3 pp on paraphrase. Entropy-gap and Binoculars are unchanged on paraphrase (75.8%, 80.8% raw).
  - Clipping "may come at the cost of reduced clean-text detection".

  — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**

**Related possibility and guarantee work (2025–26)**
- Watermark detection under human edits: Li, Ruan, Wang, Long, Su, "Robust detection of watermarks for LLMs under human edits", JRSS-B 88(2), 2026. It models edits as mixtures and uses a truncated test. — cited in [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) and [arXiv:2607.21958](https://arxiv.org/abs/2607.21958) **[REF]**
- Li, Ruan, Wang, Long, Su, "A statistical framework of watermarks for LLMs: pivot, detection efficiency and optimal rules", Annals of Statistics 53(1), 2025: a pivotal-statistic framework with optimal detection rules. — cited in [arXiv:2607.21958](https://arxiv.org/abs/2607.21958) **[REF]**
- Zhou, Zhu, Yang, Shi, "Detecting LLM-generated text with performance guarantees", arXiv:2601.06586 (2026). Zhou et al., "AdaDetectGPT: adaptive detection of LLM-generated text with statistical guarantees", arXiv:2510.01268 (2025). — cited in [arXiv:2607.21958](https://arxiv.org/abs/2607.21958) **[REF/UNVERIFIED content]**
- A 2026 analytic proxy for TV between product measures ("Total Variation Distance between Product Distributions: an Analytic Proxy", arXiv:2609.21049). It characterizes TV(⊗P_i, ⊗Q_i) up to universal constants and is relevant to non-identical multi-sample detection. — [alphaXiv 2609.21049](https://www.alphaxiv.org/abs/2609.21049) **[ABS]**

### Inferences
- **Route 1 (amplification):** collect more evidence per decision. This means tokens within a long document, items per account, frames in a video, or segments in audio. With per-unit separation δ, n ≈ (2/δ²) ln(2/(1−ε)). Example: δ = 0.05 and AUROC 0.99 gives n ≈ 2·400·5.3 ≈ 4,200 independent units. Chernoff information, rather than TV, is the right per-unit currency. A multimodal detector should be built as an evidence accumulator, not a per-item classifier.
- **Route 2 (worst-case separation):** under adversarial editing, the operative quantity is D₀ (max per-token log-ratio, minimized over human kernels), and the detectable edit-rate ceiling is ε\* = 1 − e^{−D₀}. Detector training should maximize *worst-case* separation and use clipped, bounded-influence token scores.
- Possibility proofs assume the detector knows, or can approximate, m (white-box or proxy model) and a human class. Model mismatch weakens power, and the anchored-e-value results in [arXiv:2607.21958](https://arxiv.org/abs/2607.21958) show this. For an AGI generator with no proxy available, the human-side model (a composite human class) becomes the critical asset.

### Gaps
- No verified finite-sample bound on how many tokens a frontier 2026 model needs for a given TPR at FPR 10⁻³ in unwatermarked, zero-shot detection.
- Could not verify the contents of 2601.06586 and 2510.01268.
- No found theory gives multi-sample possibility bounds for images or video specifically.

---

## 3. Hypothesis-testing frameworks: Neyman–Pearson, e-values and sequential testing, conformal FPR control

### Takeaway
Fixed-sample Neyman–Pearson LRTs are optimal but break under continuous monitoring. The 2026 literature moves watermark and zero-shot detection onto **e-processes**: anytime-valid tests with Ville's-inequality FPR control under optional stopping. These offer one-pass token-level updates and positive log-growth (consistency) under the alternative. Conformal constructions give finite-sample FPR control for adaptive, within-document screening.

### Cited Findings
- **Neyman–Pearson baseline:** the LRT attains the Le Cam bound for any m, h, both single-sample and n-sample. — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- **Robust NP / Stein exponent:** 2609.29935 frames detection quality as the robust minimax Stein exponent E^rb = sup_{α_n→0} liminf (1/n) log(1/β_n). Clipped LRTs (Huber–Strassen minimax tests for capacities) achieve it under contamination. — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**
- **Luo, Mo, Xu, Li, Xie, Li, Tang (Yunnan U. / SUFE), "Efficient Online LLM Watermark Detection via Rao–Blackwellized E-Processes", arXiv:2607.21958 (24 Jul 2026)** **[FT]**:
  - E-value: E_P[E] ≤ 1 for all P ∈ 𝒫₀. The product M_t of sequential e-values is an e-process.
  - **Ville: sup_{P∈𝒫₀} P(sup_t M_t ≥ 1/α) ≤ α**, so τ_α = inf{t : M_t ≥ 1/α} is a valid level-α test under any optional stopping.
  - Gumbel-max watermark pivot: Y_t = U_{t,W_t} and Z_t = −log(1−Y_t) ~ Exp(1) under H₀. The e-process is M_t(λ) = (1−λ)^t e^{λS_t} with S_t = ΣZ_s.
  - S_t is sufficient under a surrogate exponential family q_κ(z) = (1−κ)e^{−(1−κ)z}. That is the Rao–Blackwell interpretation, following de Roos, Chugg, Grünwald, Ramdas, "Rao-Blackwellized e-variables", arXiv:2512.16759.
  - Oracle λ\* = 1 − 1/μ, where μ = E_{H1}[Z]. Plug-in and mixture e-processes keep validity.
  - Thm 4.1: under the assumptions that NTP probabilities are bounded away from 1 and NTP is m-dependent, liminf T⁻¹ log M_T(λ) > 0 a.s., so the test is consistent.
  - Empirics (OPT-1.3B, GPT-Neo-1.3B; temperatures 1.0, 0.7, 0.5): offline sum-statistics (Aaronson, Fernandez-log, Li-opt) show "substantial" sequential Type-I inflation, while the online e-processes stay ≤ 0.05. The anchored e-value method with a small-model anchor has "persistently large Type II error".
- **Related e-process watermark work:**
  - Su, Wang, Zhao, "Online LLM watermark detection via e-processes" (UPenn / Waterloo / Zhejiang), arXiv:2602.14286 (Feb 2026).
  - Huang, Xu, Ramchandran, Jiao, Jordan, "Towards Anytime-Valid Statistical Watermarking" (UC Berkeley), arXiv:2602.17608 (Feb 2026), the anchored e-value approach.
  - Chen & Wang, "Online detection of LLM-generated texts via sequential hypothesis testing by betting", arXiv:2410.22318 (2024). It covers unwatermarked detection but needs a human reference and a scoring function.

  — [arXiv:2607.21958](https://arxiv.org/abs/2607.21958) **[FT, as citations]**; [2602.14286](https://www.alphaxiv.org/abs/2602.14286), [2602.17608](https://www.alphaxiv.org/abs/2602.17608) **[ABS]**
- Robust anytime-valid testing under adaptive contamination with data-dependent stopping: Saha & Ramdas 2025. — cited in [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[REF]**
- **Conformal and FDR control:**
  - "Two Conformal Constructions for Adaptive Within-Document AI-Text Screening" (arXiv:2609.31547): false-alert control when the screener picks prefixes and detectors adaptively and may stop early. **[ABS]**
  - "Reference-Null Calibrated Thresholds for E-Processes with Applications to Conformal Martingales" (arXiv:2609.32678): sharper-than-1/α thresholds. **[ABS]**
  - "FissionGuard: Testing Local Watermark Proportions with FDR Control" (SJTU, arXiv:2610.11625). **[ABS]**

  — [2609.31547](https://www.alphaxiv.org/abs/2609.31547), [2609.32678](https://www.alphaxiv.org/abs/2609.32678), [2610.11625](https://www.alphaxiv.org/abs/2610.11625)
- Predictive likelihood ratios for keyed watermark detection, building on the Li et al. 2025 pivotal framework (UChicago, arXiv:2609.15657). — [alphaXiv 2609.15657](https://www.alphaxiv.org/abs/2609.15657) **[ABS]**

### Inferences
- An Artificial General Detector should report **e-values**, not p-values or raw scores. E-values from independent modalities or detectors combine by multiplication (independent) or averaging (arbitrary dependence) and remain valid. They support continuous monitoring of streams such as live video, chat or agent traces. They also give a principled "evidence ledger" for court and platform settings, where FPR guarantees matter more than AUROC.
- The sequential view composes naturally with Route 1: the e-process log-growth rate equals the per-unit information (≈ KL or Chernoff), so expected stopping time ≈ log(1/α) / (per-unit information).
- Conformal calibration gives distribution-free FPR control only with respect to the calibration human population. Fairness across subpopulations (non-native writers, students) requires group-conditional calibration (see 2603.20254, abstract only).

### Gaps
- Did not find e-process constructions for **unwatermarked** zero-shot detection with composite human nulls, beyond Chen & Wang 2024 (betting with a human reference).
- No e-process results found for image, audio or video detection.

---

## 4. Does the "generator converges to the human distribution" premise hold?

### Takeaway
Current evidence says no, at least for preference-optimized systems. RLHF and DPO-style alignment provably **sharpens** the base distribution, π\* ∝ π_ref^γ, γ = 1 + α/β > 1, because human preference data has a measured typicality bias (α̂ ≈ 0.57–0.65). The result is mode collapse, inter-model homogenization ("artificial hivemind"), and diversity collapse in text, image diffusion and video. Generators optimize reward, not distribution matching, so a systematic, low-entropy signature persists. The caveat: diversity is partly recoverable by prompting or fine-tuning (Verbalized Sampling recovers ≈ 67% of base diversity), and an adversary can deliberately close the gap.

### Cited Findings
- **Zhang, Yu, Chong, Sicilia, Tomz, Manning, Shi (Northeastern / Stanford / WVU), "Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity", arXiv:2510.01171, ICML 2026** **[FT]**:
  - Reward decomposition r(x,y) = r_true(x,y) + α log π_ref(y|x) + ε(x).
  - On HelpSteer correctness-matched pairs (N = 6,874): **α̂ = 0.57 ± 0.07** (Llama-3.1-405B base) and **0.65 ± 0.07** (GLM-4.5 base), p < 10⁻¹⁴. With surface-form controls the estimates are α̂ = 0.26 and 0.33, still significant.
  - Typicality-bias rate is 51.6–61.7% across 4 preference datasets and 6 base models, and it is preserved or increased after instruction tuning.
  - The KL-regularized RLHF optimum becomes **π\*(y|x) ∝ π_ref(y|x)^{γ} exp(r_true/β), γ = 1 + α/β**. On flat-reward sets S (creative tasks), Thm D.1 gives π\*(y\*|x) ≥ 1 − (|S|−1)exp(γ log ρ), so mass converges to the base mode exponentially in γ.
  - Example: "Name a US state" with direct prompting gives CA 95%, TX 4.8%.
  - VS raises diversity 1.6–2.1× and recovers 66.8% of base-model diversity.
- **Mode-collapse and homogenization literature, 2025–26** (abstracts only):
  - "Language Models are Lazy Poets: Creative Mode Collapse at Scale" (Cornell, arXiv:2610.24223).
  - "Where does output diversity collapse in post-training?" (Sheffield, arXiv:2604.16027).
  - "Annotations Mitigate Post-Training Mode Collapse" (CMU / Apple / JKU, arXiv:2605.09995): SFT biases toward low-entropy fine-tuning data.
  - "Forty Shades of Blue" (UW / Stanford, arXiv:2609.14896).
  - "The Multilingual Artificial Hivemind" (KTH, arXiv:2610.16755): inter- and intra-model collapse.
  - "Do LLMs Always Tell The Same Stories?" (Hamburg, arXiv:2606.17350).
  - "LLMs and the Homogenization of Teaching" (Stanford, arXiv:2611.14828).
  - "Measuring and Mitigating Solution Mode Collapse in RLVR" (Princeton, arXiv:2610.11064).
  - "Aligned but Flattened" (arXiv:2609.00565).

  — [2610.24223](https://www.alphaxiv.org/abs/2610.24223), [2604.16027](https://www.alphaxiv.org/abs/2604.16027), [2605.09995](https://www.alphaxiv.org/abs/2605.09995), [2609.14896](https://www.alphaxiv.org/abs/2609.14896), [2610.16755](https://www.alphaxiv.org/abs/2610.16755), [2606.17350](https://www.alphaxiv.org/abs/2606.17350), [2611.14828](https://www.alphaxiv.org/abs/2611.14828), [2610.11064](https://www.alphaxiv.org/abs/2610.11064), [2609.00565](https://www.alphaxiv.org/abs/2609.00565) **[ABS]**
- **Counter-evidence:** "Fine-Tuning Fixes Mode Collapse and Over-Dispersion in LLMs" (Northwestern / UChicago, arXiv:2609.16454) argues fine-tuning can restore calibrated diversity and also flags *over*-dispersion. — [2609.16454](https://www.alphaxiv.org/abs/2609.16454) **[ABS]**
- **Image and video generators** (abstracts only):
  - "ReNFT" (arXiv:2609.00061): "Reward post-training of diffusion generators inevitably concentrates probability mass on a few reward-favored modes."
  - "DiVid" (arXiv:2610.01661): video models "produce highly similar outputs when repeatedly sampled from the same prompt".
  - "When Pretty Isn't Useful" (DFKI, arXiv:2602.19946): modern T2I models fail as faithful synthetic-data generators despite aesthetics.

  — [2609.00061](https://www.alphaxiv.org/abs/2609.00061), [2610.01661](https://www.alphaxiv.org/abs/2610.01661), [2602.19946](https://www.alphaxiv.org/abs/2602.19946) **[ABS]**
- **Model collapse:**
  - Recursive training "erodes distributional tails and homogenizes outputs" (arXiv:2606.13732, NUS / ZJU / CUHK).
  - A diffusion model-collapse analysis from a generalization-to-memorization angle (arXiv:2509.16499).
  - Shumailov et al., "AI models collapse when trained on recursively generated data", Nature 2024 (preprint "The Curse of Recursion", arXiv:2305.17493).

  — [2606.13732](https://www.alphaxiv.org/abs/2606.13732), [2509.16499](https://www.alphaxiv.org/abs/2509.16499) **[ABS]**; Shumailov **[REF/UNVERIFIED from memory]**
- Chakraborty et al. argue exact m = h is implausible because human diversity is vast. — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736) **[FT]**
- **Adversarial closing of the gap:** with m human samples from a target writer, guided paraphrasing converges to that writer's distribution at the rates in Q1(c). — [arXiv:2608.26797](https://arxiv.org/abs/2608.26797) **[FT]**

### Inferences
- **Route 3 (exploit the objective mismatch):** a generator trained to maximize preference reward under a KL leash is pushed **away** from h toward a sharpened π_ref^γ. Detectable signatures follow: lower entropy and typicality-skewed likelihood, reduced cross-sample diversity, and inter-model convergence. Their strength grows with γ = 1 + α/β, that is with stronger RLHF or a weaker KL leash. Population-level diversity statistics (for example, entropy of k samples for the same prompt, or corpus-level homogenization) are a natural multi-sample detector, and they are hard for a single-output paraphraser to fix.
- The signature is not guaranteed to persist. Verbalized Sampling, distribution-matching fine-tuning (2609.16454) and human-calibrated rewriting (2608.26797) can each close it. An Artificial General Detector should therefore treat "objective mismatch" as an exploitable default for non-adversarial content, not as a security guarantee.
- Model collapse in the wild (synthetic content contaminating training data) also contaminates the *human* reference distribution over time. That argues for frozen, timestamped human reference corpora, and for provenance of human capture.

### Gaps
- No quantitative TV or Chernoff estimates found for frontier 2026 models vs. human text by domain; the papers report diversity metrics, not divergence to h.
- Image, audio and video evidence above comes from abstracts only. No formal γ-sharpening analog was verified for diffusion reward fine-tuning beyond the ReNFT abstract.

---

## 5. Cryptographic results: undetectable, publicly detectable, PRC-based watermarks, unforgeability and robustness

### Takeaway
Cryptography gives the strongest *possibility* results:
- Watermarks can be computationally **undetectable**: indistinguishable from the unwatermarked model, so there is zero quality loss, given enough entropy.
- They can be **publicly detectable and unforgeable**, via embedded digital signatures.
- They can be **robust** to a constant rate of substitutions and deletions, via pseudorandom error-correcting codes.

The limits are equally sharp. Robustness is capped at 1 − 1/q independent corruption (½ for bits). Strong robustness against quality-oracle attackers is impossible (WiTS). Low-entropy outputs cannot be watermarked undetectably. A watermark proves "came from keyed model K". It can never prove "human-made", and it is absent from open-weight or unwatermarked generators.

### Cited Findings
- **Christ, Gunn, Zamir, "Undetectable Watermarks for Language Models"** (Columbia / UC Berkeley / Princeton / Google), arXiv:2306.09194, COLT 2024 (PMLR pp. 1125–1139).
  - Undetectability: no efficient adversary with adaptive query access can distinguish watermarked from original model outputs, under standard cryptographic assumptions (one-way functions).
  - Detection requires the key, plus sufficient empirical entropy in the output.

  — [arXiv:2306.09194](https://arxiv.org/abs/2306.09194) **[ABS + REF from 2607.21958; details of the assumption and entropy requirement are from my knowledge, not full-text verified]**
- **Christ & Gunn, "Pseudorandom Error-Correcting Codes"**, arXiv:2402.09370, CRYPTO 2024 (LNCS 14925, pp. 325–347).
  - PRCs are error-correcting codes where "any polynomial number of codewords are pseudorandom to any computationally bounded adversary".
  - They yield "an undetectable watermarking scheme for outputs of language models that is robust to cropping and a constant rate of random substitutions and deletions".
  - The authors state PRCs are equivalent to (robust) undetectable watermarks.

  — [arXiv:2402.09370](https://arxiv.org/abs/2402.09370) (via search snippet), [arXiv:2512.08918 abstract](https://www.alphaxiv.org/abs/2512.08918), [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[ABS/FT-citation]**
- PRC robustness is optimal in the independent-error model (α < (1−δ)/2 achieved; > ½ impossible). — [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**
- **Fairoze, Garg, Jha, Mahloujifar, Mahmoody, Wang, "Publicly-Detectable Watermarking for Language Models"**, arXiv:2310.18491, IACR Communications in Cryptology 2024 (ePrint 2023/1661).
  - Embeds a publicly verifiable signature by rejection sampling, so anyone can detect.
  - Unforgeability comes from the signature scheme.
  - Robustness holds only "as long as a small window of the generated content remains unmodified" (characterization from 2509.10577).

  — [arXiv:2310.18491](https://arxiv.org/abs/2310.18491) **[ABS/search]**; [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**
- Fairoze et al. 2025, "On the Difficulty of Constructing a Robust and Publicly-Detectable Watermark" (images), arXiv:2502.04901: a scheme that is provably unforgeable and publicly detectable but has limited robustness is achievable. — [arXiv:2502.04901](https://arxiv.org/abs/2502.04901) **[search snippet]**
- **Follow-ups, 2024–26** (abstracts only):
  - Undetectable watermark for generative image models (UC Berkeley, arXiv:2410.07369); this is Gunn–Zhao–Song, ICLR 2025, the target of the 2509.10577 crop attack.
  - "Ideal Pseudorandom Codes" (Alrabiah, Ananth, Christ, Dodis, Gunn, STOC 2025).
  - "Improved Pseudorandom Codes from Permuted Puzzles" (arXiv:2512.08918).
  - "Cryptanalysis of LDPC-Based Pseudorandom Error-Correcting Codes" (arXiv:2512.17310), which attacks the LDPC instantiation.
  - "High-Rate Public-Key Pseudorandom Codes for Edit Errors" (arXiv:2605.19402).
  - "Unforgeable Watermarks for Language Models via Robust Signatures" (UW / UChicago, arXiv:2602.15323).
  - "Can we Watermark Low-Entropy LLM Outputs?" (arXiv:2604.12051).
  - "Could LLM Watermark Detection be Public?" (Meta / UMD, arXiv:2610.12106).
  - "Reject and Report: Forgery-Evident Undetectable Watermarks for Generative Image Models" (Waterloo / Vector / KTH, arXiv:2611.25226).
  - "Provably Secure Diffusion Watermarking Against Removal Adversaries with Batched Detector Access" (NUS, arXiv:2610.39189).
  - "Attribute-based Undetectable Watermarking" (CMU / USC / UW, arXiv:2608.03174).

  — [2410.07369](https://www.alphaxiv.org/abs/2410.07369), [2512.08918](https://www.alphaxiv.org/abs/2512.08918), [2512.17310](https://www.alphaxiv.org/abs/2512.17310), [2605.19402](https://www.alphaxiv.org/abs/2605.19402), [2602.15323](https://www.alphaxiv.org/abs/2602.15323), [2604.12051](https://www.alphaxiv.org/abs/2604.12051), [2610.12106](https://www.alphaxiv.org/abs/2610.12106), [2611.25226](https://www.alphaxiv.org/abs/2611.25226), [2610.39189](https://www.alphaxiv.org/abs/2610.39189), [2608.03174](https://www.alphaxiv.org/abs/2608.03174) **[ABS]**; STOC 2025 paper cited in [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[REF]**
- Deployed statistical watermark: Dathathri et al., "Scalable watermarking for identifying large language model outputs" (SynthID-Text), Nature 634, 818–823 (2024). — cited in [arXiv:2607.21958](https://arxiv.org/abs/2607.21958) **[REF]**
- Image watermarks are fragile in a way text watermarks are not: one benign transform can erase them. In text, removal "typically requires extensive edits that alter the content". — [arXiv:2509.10577](https://arxiv.org/abs/2509.10577) **[FT]**

### Inferences
- What cryptography proves, in summary:
  - **Unforgeability** (soundness and spoofing resistance) is achievable with signatures or MACs. Public verifiability is achievable but trades off against robustness.
  - **Undetectability** is achievable given enough entropy.
  - **Robustness** is achievable only up to the coding limit and only for bounded or independent edit models. It is impossible against an oracle-equipped quality-preserving attacker (WiTS).
- Unforgeability is the property that survives AGI-level generators. That favors **positive provenance**: signing *authentic* (human-captured or camera-captured) content, for which forging needs a key, not quality. Negative watermarking of AI content can be stripped.
- Watermarks raise Chernoff information per token by design (Chakraborty, Remark 1). They are therefore best seen as a way to make Route 1 cheap, not as a standalone defense.

### Gaps
- Did not read 2306.09194, 2402.09370 or 2310.18491 in full text in this session, so exact formal statements (entropy thresholds, query bounds, assumptions such as LPN or planted XOR for PRCs) are unverified here.
- Did not verify the outcome of the LDPC-PRC cryptanalysis (2512.17310): whether it breaks undetectability for practical parameters.
- No sources found on C2PA-style signed capture as a formal cryptographic result. That would be the "provenance of the real" counterpart; the Brennan Center mentions C2PA only as a policy mitigation.

---

## 6. How do mixed authorship and the "liar's dividend" change the framing?

### Takeaway
Mixed authorship turns detection from a binary test into **estimation and localization**: which fraction of the content, and which segments, came from the machine. 2025–26 theory gives optimal proportion estimators, localization rates and FDR-controlled segment tests. Contamination theory (Q1, Q2) gives the exact edit-rate at which a document can no longer be attributed. The liar's dividend shows that false positives *and* the mere existence of undetectable fakes have social costs. The objective should be calibrated, evidence-weighted provenance claims (e-values, proportions), not binary verdicts. Authenticating real content is part of the job.

### Cited Findings
- Mixed-source watermark theory (2025–26; abstracts only unless noted):
  - "Optimal Estimation of Watermark Proportions in Hybrid AI-Human Texts" (UPenn / Yale, arXiv:2506.22343).
  - "Optimal Watermark Localization in Mixed-Source LLM Texts" (Stanford / UPenn, arXiv:2608.14906).
  - "Simultaneous Inference for Watermark Proportions in LLM-Generated Text" (ZJU, arXiv:2611.32674).
  - "FissionGuard: … Local Watermark Proportions with FDR Control" (SJTU, arXiv:2610.11625).
  - "Adaptive Testing for Segmenting Watermarked Texts" (arXiv:2511.06645).
  - "Query-efficient scan-and-search watermark localization" (CityU HK, arXiv:2611.02030).

  — [2506.22343](https://www.alphaxiv.org/abs/2506.22343), [2608.14906](https://www.alphaxiv.org/abs/2608.14906), [2611.32674](https://www.alphaxiv.org/abs/2611.32674), [2610.11625](https://www.alphaxiv.org/abs/2610.11625), [2511.06645](https://www.alphaxiv.org/abs/2511.06645), [2611.02030](https://www.alphaxiv.org/abs/2611.02030) **[ABS]**
- Unwatermarked mixed authorship: the Huber-contamination boundary D₀ vs −log(1−ε) is exactly a mixed-authorship threshold. Human-replacement rate ε above 1 − e^{−D₀} makes a document unattributable to the machine for every test. — [arXiv:2609.29935](https://arxiv.org/abs/2609.29935) **[FT]**
- "Likelihood Is Not Authorship: Can We Reliably Measure Human Contribution in AI-Assisted Writing?" (Purdue, arXiv:2610.19767) argues the relevant question is now *how much* humans contributed, not *whether* AI was used. — [2610.19767](https://www.alphaxiv.org/abs/2610.19767) **[ABS]**
- "'Your AI Text is not Mine': Redefining and Evaluating AI-generated Text Detection under Realistic Assumptions" (UKP Lab TU Darmstadt / ATHENE, arXiv:2606.04906) argues the field lacks a shared definition of *harmful* use. — [2606.04906](https://www.alphaxiv.org/abs/2606.04906) **[ABS]**
- **Liar's dividend** (Chesney & Citron): realistic deepfakes make false "it's fake" claims more credible. — [Brookings](https://www.brookings.edu/articles/watch-out-for-false-claims-of-deepfakes-and-actual-deepfakes-this-election-year); [Brennan Center](https://www.brennancenter.org/our-work/research-reports/deepfakes-elections-and-shrinking-liars-dividend)
- Experiments by Schiff & Schiff (summarized by Brookings) found false misinformation claims work for text-reported scandals, mostly not for video. Fact-checking can eliminate the dividend. — [Brookings](https://www.brookings.edu/articles/watch-out-for-false-claims-of-deepfakes-and-actual-deepfakes-this-election-year) **[secondary]**
- The Brennan Center documents attempted "deepfake defenses" in court, and C2PA provenance appears as a mitigation. — [Brennan Center](https://www.brennancenter.org/our-work/research-reports/deepfakes-elections-and-shrinking-liars-dividend)
- Chesney, Citron and Farid (2020) reject the claim that detection "inevitably will win the day" in the cat-and-mouse game. — [Lawfare via Berkeley iSchool](https://www.ischool.berkeley.edu/news/2020/alls-clear-deepfakes-think-again) **[secondary/snippet]**
- Detector bias: perplexity-based detectors misclassify non-native English writing as AI (Liang et al. 2023), and WiTS cites OpenAI's FAQ stating that AI detectors do not work reliably. — [arXiv:2304.04736](https://arxiv.org/abs/2304.04736); [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) **[FT]**

### Inferences
- **Reframing 1:** output a *proportion and segment map with uncertainty* (simultaneous confidence sets, FDR-controlled segments) instead of "AI / human". Contamination theory shows that below threshold the machine fraction is identifiable, and above it no claim should be made.
- **Reframing 2:** the liar's dividend makes **false negatives on authentic content**, meaning the inability to prove something is real, as harmful as missed fakes. An Artificial General Detector should therefore pair AI detection with authenticity verification (signed capture and provenance chains). This is the one direction where cryptographic unforgeability is not undermined by generator quality.
- **Reframing 3:** with calibrated e-values, a detector can state "evidence ratio X against human origin under null class 𝒫₀". That is robust to over-claiming, and FPR control is explicit, which addresses fairness and liar's-dividend abuse.

### Gaps
- No formal (mathematical) model of the liar's dividend was found linking detector FPR/FNR to societal trust. The evidence is legal commentary and a small number of experiments (Schiff & Schiff, not read directly).
- Mixed-authorship theory for unwatermarked content and for non-text modalities (spliced images, partially synthetic audio and video) was not found beyond the Markov-text contamination model.

---

### Cross-cutting summary of "breakthrough routes" (for the report writer)

| Route | Formal basis | Condition for detectability | Defeated by |
|---|---|---|---|
| R1. Evidence amplification (multi-sample / long-sequence) | TV(m^⊗n,h^⊗n) = 1 − e^{−n I_c + o(n)}; n ≥ (1/δ²) log(2/(1−ε)) [2304.04736] | m ≠ h; enough (weakly dependent) units | Human-guided paraphrase converging to target h [2608.26797]; contamination above threshold |
| R2. Worst-case-robust tests (clipping) | D₀ > −log(1−ε) gives β ≤ e^{−cn} [2609.29935] | Edit rate ε < 1 − e^{−D₀} | ε ≥ 1 − e^{−D₀} (exact reproduction of a human source) |
| R3. Objective-mismatch signatures | π\* ∝ π_ref^{1+α/β}, α̂ ≈ 0.57–0.65 [2510.01171] | Preference-optimized generator, no diversity repair | Verbalized Sampling, distribution-matching fine-tuning, adversarial rewriting |
| R4. Keyed watermarks (statistical or PRC) | Pivot / e-process tests; PRC robust to α < ½ [2402.09370, 2509.10577, 2607.21958] | Cooperative generator, entropy, edits below coding limit | WiTS random walk [2311.04378]; > ½ corruption; crop-resize on images; open-weight models |
| R5. Unforgeable provenance (signatures) | Digital-signature unforgeability [2310.18491, 2602.15323] | Key holder signs; content unmodified (or robust-signature window) | Removal (cannot prove AI), but forging needs the key, so this is strongest for *authenticating the real* |
| R6. Sequential / e-value accounting | Ville: P(sup M_t ≥ 1/α) ≤ α [2607.21958] | Valid null model | Null misspecification (composite human class) |
