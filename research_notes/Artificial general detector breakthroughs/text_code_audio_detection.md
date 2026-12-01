# Generalizable Detection of AI-Generated Text, Code and Speech/Audio: 2025–2026 Breakthroughs and Robustness

Notes compiled 2026-12-01. Convention: items tagged **[prior knowledge, not re-verified]** come from the researcher's background knowledge of well-known papers. They were not re-fetched in this session, so the report writer should treat them as lower confidence. Everything else was read from the cited source in this session. Several 2026 arXiv papers (IDs 26xx.xxxxx) are very recent preprints that have not been peer reviewed, and some are single-author.

---

## 1. Text, zero-shot: Binoculars, Fast-DetectGPT, DetectGPT, DNA-GPT, Glimpse, and 2025–2026 zero-shot advances

### Takeaway
Binoculars, a dual-model cross-perplexity score, is still the strongest open zero-shot baseline in independent 2026 comparisons (AUC around 0.93–0.97 on English in-domain sets). It degrades badly on non-English text, on the 2026 generation of models, and on humanized or style-transfer text, where both Binoculars and Fast-DetectGPT fall below chance. Zero-shot scores are best used as one calibrated feature (as in NormDetect) rather than as the final verdict.

### Cited Findings
- Glimpse (ICLR 2025) extends white-box scores such as Fast-DetectGPT to proprietary models by estimating full distributions from top-k API probabilities. Glimpse with Fast-DetectGPT and GPT-3.5 reaches an average AUROC of about 0.95 across five recent source models, a "51% improvement relative to the remaining space of the open-source baseline". — [arXiv 2412.11506](https://arxiv.org/abs/2412.11506)
- Independent 2026 comparison: in-domain AUC from the linear-probe paper (1,500 training / 500 test examples per subset, balanced, attacks included). On DetectRL, Binoculars scores ArXiv 0.939, Reddit 0.942, Yelp 0.966, News 0.868. On MultiSocial it scores en 0.808, de 0.747, ru 0.712, zh 0.743. On RAID generators: Cohere 0.931, GPT-4 0.896, Llama 0.949, Mistral 0.921. On TSM tasks it collapses: first paragraph 0.567, paragraph extension 0.493, summarization 0.629, style transfer 0.543. Fast-DetectGPT scores lower almost everywhere (RAID-GPT4 0.744, MultiSocial-zh 0.625, TSM-PE 0.435). — [arXiv 2608.24780](https://arxiv.org/abs/2608.24780)
- WaveDetect paper, RAID test set: Binoculars average AUROC is 0.8414. WaveDetect reports TPR@0.1%FPR about 19 points above Binoculars (54.70% for WaveDetect, so Binoculars is roughly 35%). — [arXiv 2606.23336](https://arxiv.org/abs/2606.23336)
- NormDetect (Oct 2026): "normalized Binoculars still misses about half of machine text at a strict FPR" on eight RAID sections with 11 attacks. NormDetect anchors a learned per-section head to the normalized Binoculars score (Falcon-7B pair) and calibrates one threshold on human text only. This adds 5.0 recall points at 0.1% calibrated FPR while keeping human FPR at or below 1% in every section. — [arXiv 2610.41459](https://arxiv.org/abs/2610.41459)
- Humanizer audit (Oct 2026): on AI-styled rewrites by 2026 models, Fast-DetectGPT and Binoculars score below chance (AUROC 0.37 and 0.39). — [arXiv 2611.00359](https://arxiv.org/abs/2611.00359)
- Multilingual (DetectRL-X, 8 languages, 3.46M samples). Trained/calibrated on English, Binoculars gets binary F1 between 60.5 (zh) and 82.5 (de), with an average of 73.9. Fast-DetectGPT averages about 53 binary F1 and Lastde++ about 39 (near chance). Statistical methods lose about 17% on high-complexity languages (Arabic, Russian, Chinese). — [arXiv 2605.15518](https://arxiv.org/abs/2605.15518)
- Other 2026 zero-shot proposals (abstracts only, numbers not extracted): Context Perturbation Discrepancy ([2611.32778](https://arxiv.org/abs/2611.32778)), Local Entropy Fluctuations for black-box detection ([2610.33767](https://arxiv.org/abs/2610.33767)), Luminol-AIDetect, which uses perplexity under text shuffling ([2604.25860](https://arxiv.org/abs/2604.25860)), Triospect ([2606.31074](https://arxiv.org/abs/2606.31074)), and multi-view Gaussian processes ([2606.14060](https://arxiv.org/abs/2606.14060)).
- **[prior knowledge, not re-verified]**
  - Binoculars (Hans et al., ICML 2024, [arXiv 2401.12070](https://arxiv.org/abs/2401.12070)) uses a Falcon-7B / Falcon-7B-instruct pair and reported over 90% detection of ChatGPT text at 0.01% FPR on its own news/essay sets.
  - Fast-DetectGPT ([arXiv 2310.05130](https://arxiv.org/abs/2310.05130)) uses conditional probability curvature. It is about 340x faster than DetectGPT, with about a 75% relative AUROC improvement.
  - DetectGPT ([arXiv 2301.11305](https://arxiv.org/abs/2301.11305)) needs about 100 T5 perturbations per text.
  - DNA-GPT ([arXiv 2305.17359](https://arxiv.org/abs/2305.17359)) truncates the text, regenerates continuations and compares n-gram divergence. It works black-box but costs many API calls.

### Inferences
- In the prototype, the 2019 GPT-2 RoBERTa detector should be replaced by Binoculars (or Fast-DetectGPT with a modern multilingual scoring model such as Qwen2.5/Qwen3 base and instruct) as the zero-shot feature. Its threshold should be calibrated on in-language human text to a target FPR (NormDetect style), not left at a raw 0.5 cutoff.
- No pure zero-shot method should be trusted alone against humanized text or in Indonesian.

### Gaps
- Binoculars on Indonesian text: no measured number was found in any source this session.
- The absolute recall of NormDetect at 0.1% FPR is not in the abstract.

---

## 2. Text, supervised: linear probes, RADAR, Ghostbuster, WaveDetect, contrastive and DeTeCtive-style methods

### Takeaway
The 2026 consensus is that representation-based detectors beat token-statistic and fine-tuned-classifier approaches out of domain. Two families stand out. Linear probes on frozen mid-layer LLM activations are cheap, need fewer than 100 samples, and transfer across languages. Spectral features of the token-probability signal (WaveDetect) are the more robust option against attacks, model drift and domain shift. Commercial systems (Pangram 4) report ultra-low FPR, but their numbers are self-reported.

### Cited Findings
- **Linear probing** (Quaremba et al., King's College London and Wikimedia, arXiv 2608.24780, Aug 2026).
  - Setup: logistic-regression probes (L2, C=1) on frozen Llama-3-8B hidden states. Features are PCA-reduced to 2.4% of the dimensions. Two variants: LLP (one probe per layer, averaged) and CLP (one probe on concatenated layers).
  - Representations: MGT and human text become linearly separable from about layer 6 onward. MGT representations are "compressed, more anisotropic, lower-dimensional".
  - In-domain AUC, LLP:
    - DetectRL: 1.000 on all four domains.
    - MultiSocial: en 0.957, de 0.934, ru 0.921, zh 0.944.
    - RAID: Cohere 0.971, GPT-4 0.993, Llama 0.995, Mistral 0.993.
    - TSM: FP 0.971, PE 0.942, SUM 0.978, TST 0.896.
    - Margin over the best of 16 baselines: +0.04 to +18.85 AUC. Baselines include Binoculars, BiScope, TextFluoroscopy, RADAR, RepreGuard and fine-tuned RoBERTa.
  - Out of domain: LLP beats training-based detectors by +0.39 to +11.89 AUC. Cross-lingual transfer works, including ru to zh: OOD zh 0.870 against 0.821 for TextFluoroscopy.
  - Sample efficiency: near-peak performance with only 10–100 training samples.
  - The probe direction is shared across datasets and gives a continuous "machineness" score usable for AI-edit estimation. Code is said to be on GitHub. — [arXiv 2608.24780](https://arxiv.org/abs/2608.24780)
- Fine-tuned RoBERTa-base is strong in domain in the same study (DetectRL 1.000, RAID 0.94–0.98) but weaker out of domain (OOD MultiSocial-zh 0.639; TSM-PE 0.737). RADAR collapses on non-English text (in-domain ru 0.332, zh 0.339). — [arXiv 2608.24780](https://arxiv.org/abs/2608.24780)
- **WaveDetect** (SUSTech, arXiv 2606.23336, Jun 2026).
  - Method: token probabilities from Qwen2.5-0.5B form a 1-D signal. A Morlet continuous wavelet transform turns it into a scalogram, which a ResNet-18 CNN classifies. Training is two-stage (frozen LM warm-up, then joint fine-tuning) with weighted cross-entropy at a 9:1 HWT:MGT ratio. It is trained on RAID (about 6M samples, split by prompt).
  - RAID test: average AUROC 0.9785, against 0.8414 for Binoculars, 0.8277 for RADAR and 0.6018 for OpenAI-RoBERTa. TPR@0.1%FPR is 54.70%.
  - Stays above 90% accuracy under zero-width and homoglyph attacks. Paraphrase is its worst attack, but it drops less than the baselines.
  - DivScore (medical and legal OOD): average AUROC 0.9560. Most stable across evolving GPT-4o/Claude/Gemini versions on EvoBench.
  - Continuous wavelet transform beats the short-time Fourier transform by +1.70 AUROC points on RAID and +5.00 on DivScore. — [arXiv 2606.23336](https://arxiv.org/abs/2606.23336)
- **Pangram 4** technical report (Jul 2026, Pangram Labs and UMD): AUROC 0.9916, FPR 0.0041%, FNR 0.3396%. It claims better detection of fine-grained edits, co-authored and interleaved text, and boundaries. The abstract names no benchmark, and this is a commercial self-report. — [arXiv 2607.27183](https://arxiv.org/abs/2607.27183)
- DeBERTa-ConPara ([2610.00883](https://arxiv.org/abs/2610.00883)) offers attack-aware, deployment-realistic training. SPADE ([2611.16929](https://arxiv.org/abs/2611.16929)) uses soft prompts. Few-shot adversarial training is in [2605.02374](https://arxiv.org/abs/2605.02374). Numbers were not extracted.
- **[prior knowledge, not re-verified]**
  - RADAR ([arXiv 2307.03838](https://arxiv.org/abs/2307.03838), NeurIPS 2023) trains a detector adversarially against a paraphraser. Checkpoint: `TrustSafeAI/RADAR-Vicuna-7B` on Hugging Face.
  - Ghostbuster ([arXiv 2305.15047](https://arxiv.org/abs/2305.15047), NAACL 2024) feeds weak-LM probability features into a feature search and a linear classifier. It reported 99.0 F1 in domain.
  - DeTeCtive ([arXiv 2410.20964](https://arxiv.org/abs/2410.20964), NeurIPS 2024) uses multi-level contrastive learning over writing styles plus a retrieval database for training-free OOD adaptation, reported as SOTA on M4/MAGE/TuringBench.

### Inferences
- The best-value recipe for the supervised text core is a linear probe (per-layer, averaged) on a frozen multilingual base LLM. Qwen2.5/3-7B or Llama-3-8B fits, with Indonesian-capable models preferred. It needs only a few hundred labeled Indonesian samples, is cheap to retrain when new generators appear, and can be fused with WaveDetect-style spectral features and Binoculars.

### Gaps
- Linear probes and WaveDetect have not been evaluated on Indonesian, and neither reports TPR@1%FPR on the full RAID leaderboard protocol.
- No exact GitHub URL for the probe code was captured.
- Whether WaveDetect checkpoints are released is unverified.

---

## 3. Text robustness and benchmarks: RAID, M4/M4GT, MAGE, DetectRL, shared tasks (COLING 2025, SemEval, PAN), TPR@1%FPR, paraphrase and humanizer attacks

### Takeaway
On seen domains and generators the problem is nearly saturated: at the COLING 2025 GenAI Task 3 on RAID, several teams exceeded 99% accuracy at 5% FPR. Robustness to unseen generators, humanizers, paraphrase and style transfer is not solved. Strict-FPR operation (at or below 1%) roughly halves recall for the best open zero-shot methods. Commercial humanizers also corrupt facts in 35–65% of documents, so humanized text is often unreliable as well as evasive.

### Cited Findings
- RAID: over 6M generations, 11 models, 8 domains, 11 adversarial attacks, 4 decoding strategies. "Current detectors are easily fooled by adversarial attacks, variations in sampling strategies, repetition penalties, and unseen generative models." The leaderboard is at raid-bench.xyz, with submissions via GitHub PR and scoring at a target FPR. — [arXiv 2405.07940](https://arxiv.org/abs/2405.07940); [PyPI raid-bench](https://pypi.org/project/raid-bench/)
- GenAI Content Detection Task 3 (COLING 2025), cross-domain on RAID: 9 teams, 23 detectors. "Multiple participants were able to obtain accuracies of over 99% on machine-generated text from RAID" at a 5% FPR, with all domains and LLMs seen in training. — [arXiv 2501.08913](https://arxiv.org/abs/2501.08913)
- GenAI Task 1 (COLING 2025): monolingual English and multilingual binary detection, with 36 and 26 teams. The top scores were not in the abstract. — [arXiv 2501.11012](https://arxiv.org/abs/2501.11012)
- Low-FPR reality: on unfamiliar domains and generators, "TPR at 1% FPR falls as low as zero" (citing Tufts et al., 2025). In an audit of four detectors on 1,992 everyday-genre excerpts, open systems mislabeled up to 78% of human text as AI. At a 0.5% FPR ceiling only one commercial system kept meaningful detection (citing Jabarian and Imas, 2025). — summarized in [arXiv 2611.05385](https://arxiv.org/abs/2611.05385)
- Humanizers:
  - DAMAGE (Pangram, Jan 2025) studies 19 humanizer and paraphrasing tools. Many detectors fail on humanized text. A data-centric augmentation detector stays robust at low FPR and generalizes across humanizers, including against a fine-tuned attacker. Exact rates are not in the abstract. — [arXiv 2501.03437](https://arxiv.org/abs/2501.03437)
  - Oct 2026 audit of 11 commercial humanizers and one open 12B model. All 11 commercial tools changed or dropped at least one number, date, name or quote in 35–65% of documents that contained one. The best detector, Jev, reached AUROC 0.864 (CI 0.827–0.902) on human versus humanized text, 0.18–0.22 above Binoculars, Fast-DetectGPT and RADAR. Jev still flagged 24% of human originals at a 0.5 threshold. — [arXiv 2611.00359](https://arxiv.org/abs/2611.00359)
  - Evasion attacks: MASH style humanization ([2601.08564](https://arxiv.org/abs/2601.08564)) and StealthRL, an RL paraphraser that evades multiple detectors ([2602.08934](https://arxiv.org/abs/2602.08934)).
  - "Attacking only half the data" ([2610.18151](https://arxiv.org/abs/2610.18151)) argues that robustness evaluations must also perturb human text.
- DetectRL-X attacks: across 8 languages, average binary F1 ranges from 39% (seq2seq paraphrase) to 58% (back-translation). In the ternary task (with human-written, LLM-refined text, HLT) paraphrase drops F1 to 38.7%. — [arXiv 2605.15518](https://arxiv.org/abs/2605.15518)
- WaveDetect: adversarial-augmented training (RAID-all) clearly improves robustness over RAID-base. Paraphrase is still its largest drop. — [arXiv 2606.23336](https://arxiv.org/abs/2606.23336)
- Authentic-use evidence (PISA 2025, German 15-year-olds writing in English). The best detectors reach macro-F1 0.96 (texts) and 0.95 (sentences). A "student-style rewriting" prompt cuts feature-detector AI recall from 0.92 to 0.60 (gpt-4o-mini) and to 0.41 (Qwen3). A frozen Llama-3.1-8B embedding classifier keeps recall at or above 0.94 for whole texts, but only 0.59 for single sentences. — [arXiv 2611.12487](https://arxiv.org/abs/2611.12487)
- **[prior knowledge, not re-verified]**
  - M4 ([arXiv 2305.14902](https://arxiv.org/abs/2305.14902)) and M4GT-Bench (ACL 2024) are multi-generator, multi-domain and multilingual. SemEval-2024 Task 8 was built on them.
  - MAGE ([arXiv 2305.13242](https://arxiv.org/abs/2305.13242)) found OOD detection hard: its best OOD AUROC was in the mid-0.8s.
  - DetectRL ([arXiv 2410.23746](https://arxiv.org/abs/2410.23746)) covers real-world attacks.
  - PAN 2025 ran a "Voight-Kampff" generative-AI detection task (with ELOQUENT) under a mixed-authorship framing.

### Inferences
- Report and threshold at TPR@1%FPR (or 0.1%), calibrated per language and genre on held-out human text. AUROC hides failure in the accusatory regime.
- Train with humanizer and paraphrase augmentation (DAMAGE-style) and attack both classes in evaluation.

### Gaps
- The live RAID leaderboard could not be fetched (raid-bench.xyz/leaderboard returned 404 this session), so current top entries and their TPR@5%FPR are unverified. Commercial entries such as Pangram and Desklib could not be confirmed.
- Exact top-team numbers from COLING 2025 Task 1, SemEval-2026 text tasks and PAN 2025 were not retrieved.

---

## 4. Mixed and co-authored text: boundary and sentence-level authorship, non-native bias, production-condition confounds

### Takeaway
Detection is moving from binary document labels toward segmentation: change-point detection over sentence or token scores, word-level edit localization, and a ternary label that includes human-written, LLM-refined text (HLT). Ternary performance drops about 20 F1 points even for the best classifiers. Fairness problems persist. Non-native, formal, translated and template-constrained writing is pushed toward "AI", and corpus-assembly artifacts can fully explain high benchmark scores.

### Cited Findings
- Segmentation: change-point detection over detector scores (minimax-optimal weighted and generalized algorithms, with code on GitHub; [2605.03723](https://arxiv.org/abs/2605.03723)). Further segmentation methods:
  - LA-CPD ([2609.33787](https://arxiv.org/abs/2609.33787))
  - robust weighted profile-loss change-point detection ([2609.36888](https://arxiv.org/abs/2609.36888))
  - token-level detection in co-authored text ([2607.21458](https://arxiv.org/abs/2607.21458))
  - MixDetect, word-level localization of AI editing ([2609.32625](https://arxiv.org/abs/2609.32625))
  - SenFlow, inter-sentence flow ([2606.18946](https://arxiv.org/abs/2606.18946))
  - DAMASHA ([2512.04838](https://arxiv.org/abs/2512.04838))
  - C-HAT-Bench for Chinese ([2609.32770](https://arxiv.org/abs/2609.32770))
  - Numeric results were not in the abstracts read.
- DetectRL-X ternary task (human / LLM-refined / LLM-generated): the best detector, an mDeBERTa classifier, reaches 76.26% F1 overall cross-lingually. That is a 21.37-point drop from binary and a 20.55-point drop from in-distribution ternary. — [arXiv 2605.15518](https://arxiv.org/abs/2605.15518)
- Linear-probe vectors give a continuous "machineness" spectrum usable for estimating the degree of AI editing. On TSM paragraph extension (mixed human-machine) the probe gets AUC 0.942 against 0.754 for the best baseline. — [arXiv 2608.24780](https://arxiv.org/abs/2608.24780)
- Non-native bias:
  - Detectors systematically put non-native English writing into the machine class (Liang et al., 2023, [arXiv 2304.02819](https://arxiv.org/abs/2304.02819)).
  - Across sixteen systems, essays by English learners get the machine label more often (Stowe et al., 2026).
  - The BAID benchmark measures recall on under-represented groups across seven categories, including dialect and formality (Basu et al., 2026).
  - All three are cited in [arXiv 2611.05385](https://arxiv.org/abs/2611.05385).
  - **[prior knowledge, not re-verified]** Liang et al. found that over half (about 61%) of TOEFL essays were flagged as AI on average across 7 GPT detectors, and that "literary" vocabulary enrichment of the prompts reduced the false flags.
- **Production-condition confound** (arXiv 2611.05385; single independent author; Russian; 1,882 documents; four generation channels over 45 tasks; procedures pre-registered in stages).
  - Changing only the task mode, with model and task held fixed, shifted all four machine-likeness procedures (interpretable index, trained classifier, zero-shot metric, LLM judge). The directions disagreed: three were negative, the judge was positive, and no interval covered zero.
  - A single-feature baseline on the source identifier reached median AUROC 1.0000 across 13 group splits, above a 22-feature style model at 0.9973. Origin is confounded with how the corpus was assembled.
  - Removing emphasis markers, with no change to the text itself, "flipped a confident machine verdict to human for every applicable model".
  - The trained classifier also learned a collection artifact: verbatim sentence repeats occur only in human documents, and sentence duplication shifts the adjacent-sentence cosine-variance feature by 7.86σ toward "human". — [arXiv 2611.05385](https://arxiv.org/abs/2611.05385)
- Kazakh study ("Unchecked or Falsely Accused?") measures false flags on human Kazakh text dated before ChatGPT. — [arXiv 2610.15870](https://arxiv.org/abs/2610.15870)

### Inferences
- The Artificial General Detector should output sentence- or segment-level scores with a change-point layer, not just one probability, and should offer a "human-written, AI-refined" class.
- Preprocessing (markdown stripping, whitespace normalization, Unicode NFKC, removal of zero-width characters) must be fixed and versioned because it changes verdicts.
- Formal, translated, templated and non-native writing needs separate FPR calibration. This matters for Indonesian academic and government prose and for ESL writers.

### Gaps
- No proven fix for non-native bias was found beyond calibration, augmentation and reporting group-wise FPR. The BAID and Stowe et al. 2026 numbers were not retrieved.
- Boundary-detection metrics for the newest 2026 methods were not extracted.

---

## 5. Multilingual detection, with Indonesian and other low-resource languages

### Takeaway
Fine-tuned multilingual encoders (mDeBERTa, XLM-R) and LLM-representation probes generalize across languages far better than perplexity-based zero-shot methods. Indonesian has small, mostly news- or education-specific datasets, mainly the M4 Indonesian subset (ChatGPT only), and no strong public benchmark or released detector.

### Cited Findings
- DetectRL-X covers 8 languages (en, zh, es, ar, fr, ru, pt, de; Indonesian is not included), 6 domains, 4 generators (DeepSeek-V3, Gemini-2.5-flash, GPT-4o, Qwen-Max) and 3.46M samples. Code and data are at github.com/AIDC-AI/Marco-LLM/tree/main/DetectRL-X.
  - The mDeBERTa classifier is the most stable cross-lingually, with average binary F1 97.22, only 2.42 below in-distribution.
  - In cross-lingual binary transfer, DetectLLM-LRR drops 6.70, Binoculars 8.41 and GECScore 15.78. RepreGuard collapses when trained on some languages; trained on Russian it averages 18.4 F1.
  - Transfer from Indo-European to Semitic or Sino-Tibetan languages drops all detectors from 65–75 to 40–55 F1, an average loss of 19.15. — [arXiv 2605.15518](https://arxiv.org/abs/2605.15518)
- Linear probes on MultiSocial transfer across languages, including typologically distant pairs (ru to zh; LLP OOD de 0.882, ru 0.895, zh 0.870), which suggests a "language-agnostic MGT direction". — [arXiv 2608.24780](https://arxiv.org/abs/2608.24780)
- Indonesian resources (via web search):
  - The M4 Indonesian subset uses CNN Indonesia news, with 3,000 texts plus ChatGPT-generated articles. A 2026 IndoBERT fine-tune used a 5,774-sample M4-Indonesian set; its authors note it covers one domain and one generator. — [M4 arXiv 2305.14902](https://arxiv.org/pdf/2305.14902); [INTEC/UNM IndoBERT paper](https://journal.unm.ac.id/index.php/INTEC/article/view/14451)
  - An IJOICT (Telkom University) IndoBERT study used a balanced set of 18,750 samples (9,375 human / 9,375 AI). Public availability is unconfirmed. — [IJOICT PDF](https://journals.telkomuniversity.ac.id/ijoict/article/download/11223/3538/40508)
  - A student quiz-answer set has 819 answers (from ChatGPT-4o mini, Gemini 1.0, Bing and Perplexity), with a TF-IDF + SVM baseline. A high-school essay study and a GitHub project (Detik and Quora, with paraphrase-generated positives) also exist. — [UNNES SJI](https://journal.unnes.ac.id/journals/sji/article/download/27732/6304/112087); [GitHub kevin-wijaya](https://github.com/kevin-wijaya/AI-Generated-Text-Detection-with-Deep-Learning-Approach-on-Indonesian-Text)
- Other low-resource benchmarks from 2025–2026:
  - Urdu ([2510.16573](https://arxiv.org/abs/2510.16573))
  - Central European languages, CEAID ([2509.26051](https://arxiv.org/abs/2509.26051))
  - Kazakh ([2610.15870](https://arxiv.org/abs/2610.15870))
  - Hindi, TRIDENT/SHAKTI ([2610.41232](https://arxiv.org/abs/2610.41232))
  - Hindi, Telugu and Tamil, IndicDetect ([2608.29919](https://arxiv.org/abs/2608.29919))
  - Bengali paraphrases ([2512.21709](https://arxiv.org/abs/2512.21709))
  - BLUFF, 58 low-resource languages ([2603.00634](https://arxiv.org/abs/2603.00634))
- **[prior knowledge, not re-verified]**
  - MULTITuDE (Macko et al., EMNLP 2023) covers 11 languages, believed to exclude Indonesian.
  - The SemEval-2024 Task 8 / M4GT multilingual track is believed to include Indonesian.
  - IndoBERT (indobenchmark/indobert-base-p1) and IndoBERTweet are the standard Indonesian encoders.

### Inferences
- Indonesian recipe:
  1. Build an in-house corpus that pairs human text written before 2022 (Indonesian Wikipedia, Kompas/Detik/CNN-Indonesia archives, theses and student essays, social media) with fresh generations from current models (GPT-4o/5-class, Gemini, Claude, Qwen, Llama, SeaLLM/Sahabat-AI/Komodo). Include polish, expand and condense refinements plus Indonesian paraphrase and back-translation attacks.
  2. Train an XLM-R/mDeBERTa-v3 classifier and a linear probe on a multilingual LLM that knows Indonesian (e.g. Qwen2.5-7B, Llama-3.1-8B, SeaLLMs).
  3. Calibrate thresholds on Indonesian human text, split by register (formal/academic versus informal).
- Expect zero-shot perplexity methods to perform near or below their English levels in Indonesian. Use them only as fused features.

### Gaps
- No published Indonesian results exist for Binoculars, Fast-DetectGPT, linear probes or WaveDetect.
- No "IndoNLP AI-text corpus" was found. The closest is the M4 Indonesian subset.

---

## 6. Code: detection of AI-generated code (DetectCodeGPT, GPTSniffer, 2025–2026 work) and benchmarks

### Takeaway
Code detection lags behind text. On the 2M-sample AICD Bench (2026), even the best model (ModernBERT) falls "well short of practical requirements". In robust binary classification under language and domain shift, a simple SVM beats deep models but is still "below random guessing". Detectors over-rely on competitive-programming templates, falsely flag atypical human code, and become obsolete as generators change (a "half-life").

### Cited Findings
- **AICD Bench** (MBZUAI, TU Darmstadt and INSAIT, Feb 2026): 2.05M samples, 77 generators across 11 families including reasoning models, and 9 languages (Python, Java, C++, C, Go, PHP, C#, JavaScript, Rust).
  - Task 1: robust binary classification. Training uses Python/Java/C++ algorithmic code. Testing covers unseen languages and domains (research code, general software).
  - Task 2: model-family attribution.
  - Task 3: four-way classification (human / machine / hybrid / adversarial).
  - ModernBERT is best on 2 of 3 tasks. On Task 1, all models misclassify some human code as AI, while no AI sample fools every model.
  - SHAP shows a bias toward `#include`, `class Solution` and loop scaffolding.
  - Data: huggingface.co/AICD-bench. — [arXiv 2602.02079](https://arxiv.org/abs/2602.02079)
- **DroidCollection / Droid** (MBZUAI, Jul 2025): over 1M samples, 7 languages, 43 LLMs, with adversarial samples from LLMs trained to evade detection. — [arXiv 2507.10583](https://arxiv.org/abs/2507.10583)
- **CodeMirage** (Purdue, 2025): 210K samples, 10 languages, 10 production LLMs, including paraphrased code. Fine-tuned CodeT5+ exceeds 80% F1 on unseen generators and paraphrases, which suggests saturation (as characterized by AICD Bench). — [arXiv 2506.11059](https://arxiv.org/abs/2506.11059)
- **SemEval-2026 Task 13** (machine-generated code detection): Subtask A is binary, with generalization to unseen languages and domains. UCSC-NLP reports macro-F1 0.845 on the OOD test set (5 unseen languages, 2 unseen domains); this is self-reported and its rank is unconfirmed. Other teams report large in-domain-to-OOD gaps. TF-IDF and character n-grams transferred poorly from LeetCode training to production code. — [ACL Anthology 2026.semeval-1.445](https://aclanthology.org/2026.semeval-1.445/); [UCSC-NLP arXiv 2604.26990](https://arxiv.org/abs/2604.26990); [mcdok arXiv 2604.21365](https://arxiv.org/abs/2604.21365)
- "Code Detectors Have a Half-Life" (Luxembourg, Oct 2026) documents obsolescence across generator generations and "metric illusions". — [arXiv 2610.01664](https://arxiv.org/abs/2610.01664)
- Other 2026 work:
  - Multi-granularity detection and localization of AI-involved code, from tokens to files ([2610.27863](https://arxiv.org/abs/2610.27863))
  - HybridCodeAuthorship, line-level, from Capital One ([2606.12620](https://arxiv.org/abs/2606.12620))
  - Detecting AI-agent commits (Claude Code, Copilot agent, Cursor) without authorship signatures ([2610.36229](https://arxiv.org/abs/2610.36229))
  - LLMSniffer, GraphCodeBERT with supervised contrastive learning ([2604.16058](https://arxiv.org/abs/2604.16058))
  - "Whitespaces Don't Lie" feature approaches ([2601.19264](https://arxiv.org/abs/2601.19264))
  - Code fingerprints for attribution ([2603.04212](https://arxiv.org/abs/2603.04212))
  - Adversarial training for subtly modified code ([2507.13123](https://arxiv.org/abs/2507.13123))
  - Perplexity efficacy depends on the language ([2412.16525](https://arxiv.org/abs/2412.16525))
- **[prior knowledge, not re-verified]**
  - DetectCodeGPT ([arXiv 2401.06461](https://arxiv.org/abs/2401.06461), ICSE 2025) is a zero-shot perturbation method that inserts spaces and newlines, exploiting the fact that LLM code is stylistically more regular.
  - GPTSniffer (Nguyen et al., 2023/2024) is a fine-tuned CodeBERT classifier, strong in domain but brittle across domains.
  - The "How Far Are We?" study ([arXiv 2411.04299](https://arxiv.org/abs/2411.04299)) found general-purpose text detectors perform poorly on code.

### Inferences
- Code recipe:
  1. Fine-tune ModernBERT or UniXcoder/CodeT5+ on DroidCollection plus AICD Bench training splits, with adversarial and hybrid classes.
  2. Add language-agnostic stylometric features (whitespace, comment density, identifier entropy, AST depth) and a Binoculars-style score from a code LM (e.g. Qwen2.5-Coder base/instruct pair).
  3. Calibrate per language and per domain.
  4. Retrain on a schedule because of the detector half-life.
  5. Present results as "AI-involvement likelihood", given high false positives on unusual human code.

### Gaps
- No verified TPR@1%FPR numbers for code.
- The official SemEval-2026 Task 13 winner and scores were not retrieved.
- Detailed AICD Bench numbers per task were not extracted from the tables.

---

## 7. Speech: SSL front-ends with AASIST, ASVspoof 5, In-the-Wild, MLAAD, partial-spoof localization, codec robustness, and 2025–2026 generalization

### Takeaway
The working recipe is a large SSL front-end (wav2vec2 XLS-R 300M/1B/2B, WavLM-Large, or the newer XEUS) with a light backend (AASIST, MHFA, SLS, Mamba). It should be trained on diverse data (ASVspoof 2019/5, MLAAD, multilingual, codec-augmented with RawBoost) rather than ASVspoof 2019 LA alone. Reported In-the-Wild EERs range from about 0.7–1.2% (XLS-R-2B with large-scale training) to about 24–34% (LA19-only training). Neural-codec resynthesis is the main 2025–2026 failure mode.

### Cited Findings
- **ASVspoof 5** (challenge held in 2024; overview published 2026): 53 teams. Track 1 primary metric is minDCF (EER secondary), with open and closed conditions. Top-5 closed-condition submissions reached minDCF below 0.5 and EER below 15%. One team's closed system got minDCF 0.3948 / EER 14.33%. In the open condition, one team reports minDCF 0.115 / EER 4.04%. Organizer baselines scored minDCF above 0.7 and EER above 29%. — [ASVspoof 5 overview arXiv 2601.03944](https://arxiv.org/html/2601.03944); [ASVspoof 5 dataset paper arXiv 2408.08739](https://arxiv.org/pdf/2408.08739); team papers [2409.01695](https://arxiv.org/pdf/2409.01695), [2408.09933](https://arxiv.org/pdf/2408.09933). The official top team was not confirmed.
- **Frozen-encoder study** (UCSB and Columbia, Nov 2026; LA19 training, no augmentation, 3 seeds). Pooled EER for LA19 / LA21 / DF21 / ITW / ASV5:
  - Fine-tuned XLSR-53 + AASIST (316M parameters trained): 2.54 / 11.75 / 6.34 / 24.37 / 27.81.
  - Frozen XEUS + MHFA (0.39M trained): 2.12 / 10.93 / 7.97 / 34.04 / 16.67, with ASV5 minDCF 0.48 against 0.77.
  - Frozen XLSR-53 is unstable: LA19 21.79±16.68.
  - Frozen WavLM-Large + MHFA: 4.47 / 22.43 / 9.73 / 31.83 / 32.08.
  - The fine-tuned model's ITW EER varies from 18.93 to 31.37 across seeds. Out-of-domain EER does not track development EER, so single-seed OOD claims are unreliable.
  - WeDefense toolkit: MHFA beats AASIST on PartialSpoof (0.80% vs 1.04%) and ASVspoof 5 (8.08% vs 17.11%). — [arXiv 2611.29865](https://arxiv.org/abs/2611.29865)
- In-the-Wild best reported EERs (different protocols, not directly comparable):
  - 0.73% EER for Wav2Vec2 XLS-R-2B + GF backend (Fraunhofer, ICTAI 2025). — [Fraunhofer publica](https://publica.fraunhofer.de/handle/publica/506047)
  - 1.20% EER / 0.9987 AUROC for XLS-R-2B in the DetectZoo unified toolkit, where an XLS-R + SLS baseline reproduced at 12.80%. — [arXiv 2606.04205](https://arxiv.org/pdf/2606.04205)
  - 5.85% for Fake-Mamba, XLSR + bidirectional Mamba. — [arXiv 2508.09294](https://arxiv.org/abs/2508.09294v1)
  - 4.70% for BreathNet (LA19-trained). — [arXiv 2602.13596](https://arxiv.org/html/2602.13596v1)
  - These figures were extracted via search summaries; the ICTAI table was not opened.
- **Codec robustness**: the Audio Neural Codec-Spoof dataset applies 7 neural codecs to existing ADD benchmarks. SOTA models "degrade drastically", and systems trained on codec-resynthesized data are the most vulnerable. PCL-NET, a fine-tuned XLS-R 300M, reduces average EER under neural codec compression from 28.67% to 12.77%. — [arXiv 2610.07216](https://arxiv.org/abs/2610.07216)
  - Related: "What Survives the Codec Shift" ([2609.33375](https://arxiv.org/abs/2609.33375)).
- Partial spoof and localization: "Spoof Localization as Boundary Regression" (Nov 2026) replaces frame-level classification with boundary regression. — [arXiv 2611.29085](https://arxiv.org/abs/2611.29085)
- Generalization directions in 2026:
  - Audio LLMs with textual acoustic grounding ([2608.30622](https://arxiv.org/abs/2608.30622)); "What do deepfake detectors hear?", from SSL to audio LLMs, with speech mixed with background events ([2610.17617](https://arxiv.org/abs/2610.17617)).
  - Language orthogonalization for zero-shot cross-lingual ADD ([2609.16458](https://arxiv.org/abs/2609.16458)); multilingual coverage of frozen SSL ([2609.29138](https://arxiv.org/abs/2609.29138)).
  - Cross-layer relation modeling, CLRM ([2611.05678](https://arxiv.org/abs/2611.05678)); progressive layer-wise supervision ([2611.20630](https://arxiv.org/abs/2611.20630)).
  - Meta-learning domain generalization ([2610.10094](https://arxiv.org/abs/2610.10094)).
  - All-type benchmarks covering speech, sound, singing and music: AT-ADD ([2608.23437](https://arxiv.org/abs/2608.23437)) and Teffic-Audio ([2607.28351](https://arxiv.org/abs/2607.28351)).
  - Voiced/unvoiced interpretability, from Pindrop ([2608.24639](https://arxiv.org/abs/2608.24639)).
  - A SUPERB-style benchmark of SSL models for ADD ([2603.01482](https://arxiv.org/pdf/2603.01482)).
- **[prior knowledge, not re-verified]**
  - The In-the-Wild dataset (Müller et al., Interspeech 2022) has 37.9 h of celebrity and politician audio (the 37.9 h figure is confirmed in 2611.29865).
  - MLAAD (Müller et al., 2024) is multilingual: about 23–38 languages and over 50 TTS systems across versions, built on M-AILABS. Fraunhofer AISEC maintains it.
  - The wav2vec2-XLS-R + AASIST + RawBoost recipe comes from Tak et al. (Odyssey 2022), repo github.com/TakHemlata/SSL_Anti-spoofing.
  - AASIST is at github.com/clovaai/aasist.
  - Per-system EERs for zero-shot TTS (VALL-E, F5-TTS, ElevenLabs v3) were not found in this session.

### Inferences
- The prototype's MFCC-variance heuristic is obsolete. Replace it with:
  1. Front end: XLS-R-1B/2B or WavLM-Large (XEUS if licensing allows), fine-tuned with LoRA or used frozen with an MHFA or AASIST head.
  2. Training data: ASVspoof 2019 LA plus ASVspoof 5 plus MLAAD plus codec-resynthesized data (EnCodec, DAC, SNAC, Mimi), with RawBoost and MP3/Opus/telephony augmentation, plus Indonesian bona fide speech and Indonesian TTS fakes.
  3. A frame-level head for partial-spoof localization.
  4. Score fusion across 2–3 diverse front ends.
  5. Report EER and minDCF on In-the-Wild, ASVspoof 5 eval, and a held-out in-house set of recent commercial TTS.
- Validate with multiple seeds and do not trust single-checkpoint OOD numbers.

### Gaps
- No verified EER numbers specifically for VALL-E, F5-TTS or ElevenLabs v3 under 2025–2026 detectors.
- The ASVspoof 5 official winner table was not opened.
- MLAAD version and language counts were not re-verified.
- There is no Indonesian speech-deepfake benchmark.

---

## 8. Music and singing deepfakes: SONICS, FakeMusicCaps, SingFake, CtrSVDD; how Deezer and others detect at scale

### Takeaway
AI music detectors are near-perfect on raw Suno/Udio output because transposed-convolution decoders leave architecture-determined spectral peaks (the Deezer "fakeprint"). They collapse under resampling, speed or pitch change unless they are invariant by design, and they need retraining for each new generator architecture. Deezer runs this at industrial scale. AI tracks passed 50% of daily uploads in June/July 2026 (about 90k tracks per day) but account for only 1–3% of streams.

### Cited Findings
- Deezer scale:
  - AI uploads grew from about 10k per day (10%) in Jan 2025 to 60k (39%) in Jan 2026, 75k (44%) in Apr 2026, and over 50% (about 90k per day monthly average, June 2026) as reported in Jul 2026.
  - 13.4M AI tracks were detected and tagged in 2025.
  - Up to 85% of AI-music streams were demonetized as fraud.
  - The detection tech has been licensed commercially since Jan 2026. Sources differ on whether deployment began in Jan or Jun 2025. — [Deezer newsroom Jul 2026](https://newsroom-deezer.com/2026/07/ai-music-exceeds-50-percent-daily-uploads-deezer/); [TechCrunch Jul 2026](https://techcrunch.com/2026/07/21/music-streamer-deezer-says-more-than-50-of-daily-uploads-are-ai-generated/); [TechCrunch Apr 2026](https://www.techcrunch.com/2026/04/20/deezer-says-44-of-songs-uploaded-to-its-platform-daily-are-ai-generated/); [MBW](https://www.musicbusinessworldwide.com/60000-ai-tracks-hit-deezer-daily-as-platform-moves-to-license-detection-tech-to-wider-music-industry/)
- Deezer method:
  - Afchar et al. (ISMIR 2025) show that transposed-convolution upsampling produces spectral peaks set only by stride and hidden sample rate, independent of training data or seed. A detector that time-averages the spectrum, subtracts the lower hull over 5–16 kHz and applies logistic regression gets over 99% accuracy.
  - A Deezer CNN detector's accuracy collapses to 1–3% under pitch shift (Afchar et al., ICASSP 2025).
  - Cros Vila et al. (TISMIR 2025): resampling to 22.05 kHz alone flips labels on a large fraction of AI samples for CLAP-based, SpecTTTra and commercial (IRCAM Amplify) detectors.
  - All three are summarized in [arXiv 2607.27454](https://arxiv.org/abs/2607.27454).
- **Scale-invariant fakeprint** (Ecole Centrale de Lyon and Deezer, ISMIR 2026): log-frequency STFT remap plus a single learned cross-correlation filter with max-pooling, a few thousand parameters, and training in under 5 minutes.
  - Clean: AUC 1.000 / F1 0.998 on Suno v5.
  - Under random speed change (×0.7–1.4): AUC 0.997 / F1 0.986, against the Afchar baseline's AUC 0.817 / F1 0.675.
  - Trained clean and tested attacked: AUC at or above 0.93 on all generators.
  - Pitch shift (Rubber Band): AUC 0.920–0.963 but F1 only 0.28–0.71 at the default threshold.
  - SpecTTTra-α (SONICS) trained without Suno v5 gets AUC 0.714 on Suno v5. Neither method generalizes to unseen generator architectures without retraining.
  - Code: github.com/thomas0barand/robust-deepfake-detector. — [arXiv 2607.27454](https://arxiv.org/abs/2607.27454)
- Datasets and benchmarks:
  - SONICS (ICLR 2025): Suno and Udio songs with the SpecTTTra model ([2408.14080](https://arxiv.org/abs/2408.14080)).
  - FakeMusicCaps: text-to-music attribution ([2409.10684](https://arxiv.org/abs/2409.10684)).
  - CtrSVDD ([2406.02438](https://arxiv.org/abs/2406.02438)) and the SVDD 2024 challenge ([2408.16132](https://arxiv.org/abs/2408.16132)).
  - SingFox, a multilingual singfake corpus ([2606.18985](https://arxiv.org/abs/2606.18985)).
  - Echoes, 4,468 tracks across providers ([2603.23667](https://arxiv.org/abs/2603.23667)).
  - MUSEBENCH ([2610.20310](https://arxiv.org/abs/2610.20310)) and ArtifactBench, lineage-aware ([2609.23550](https://arxiv.org/abs/2609.23550)).
  - Hybrid human/AI stem detection ([2609.26956](https://arxiv.org/abs/2609.26956), NYU and Deezer; [2607.26874](https://arxiv.org/abs/2607.26874)).
  - Zero-shot music detection: MusicDET ([2605.18072](https://arxiv.org/abs/2605.18072)) and "Finding the noise" ([2607.25530](https://arxiv.org/abs/2607.25530)).
  - Continual enrollment, IncrementDET ([2611.32023](https://arxiv.org/abs/2611.32023)).
  - Broadcast monitoring ([2608.07359](https://arxiv.org/abs/2608.07359)).
  - Edited-audio hard negatives ([2608.14916](https://arxiv.org/abs/2608.14916)).
- XEUS beat Wav2Vec among speech embeddings for AI-generated singing, which its authors attribute to prosody and timbre coverage in pretraining. — cited in [arXiv 2611.29865](https://arxiv.org/abs/2611.29865)

### Inferences
- Music recipe: a fakeprint/log-frequency artifact detector (cheap, interpretable, invariant to speed change) combined with an embedding classifier (CLAP/MERT/XEUS + SpecTTTra-style). Add a singing-voice branch trained on CtrSVDD/SingFox after source separation. Re-enroll new generators continually. Use human review before enforcement because of hybrid works.

### Gaps
- No published Deezer production precision/recall or false-positive rate.
- Per-model numbers for SingFake/CtrSVDD SOTA were not retrieved.
- No information was found on Spotify or YouTube detection internals.

---

## 9. Deployable open-source models and checkpoints (links)

### Takeaway
Open, deployable components exist for every modality. None is accurate enough out of the box for accusatory use without local calibration, and none is validated on Indonesian.

### Cited Findings
- Text:
  - DetectRL-X code and data: github.com/AIDC-AI/Marco-LLM/tree/main/DetectRL-X ([arXiv 2605.15518](https://arxiv.org/abs/2605.15518)).
  - RAID data and evaluator: `pip install raid-bench` ([PyPI](https://pypi.org/project/raid-bench/)).
  - Linear-probe code is said to be on GitHub ([arXiv 2608.24780](https://arxiv.org/abs/2608.24780)).
- Code:
  - AICD Bench data: huggingface.co/AICD-bench ([arXiv 2602.02079](https://arxiv.org/abs/2602.02079)).
  - DroidCollection ([arXiv 2507.10583](https://arxiv.org/abs/2507.10583)).
- Audio:
  - WeDefense toolkit, with MHFA/AASIST backends (cited in [arXiv 2611.29865](https://arxiv.org/abs/2611.29865)).
  - DetectZoo, a unified toolkit for text, audio and image, including XLS-R-2B ([arXiv 2606.04205](https://arxiv.org/pdf/2606.04205)).
- Music: robust fakeprint detector at github.com/thomas0barand/robust-deepfake-detector ([arXiv 2607.27454](https://arxiv.org/abs/2607.27454)).
- **[prior knowledge, not re-verified; check licenses and versions]**
  - Binoculars: github.com/ahans30/Binoculars
  - Fast-DetectGPT: github.com/baoguangsheng/fast-detect-gpt
  - RADAR: huggingface.co/TrustSafeAI/RADAR-Vicuna-7B
  - Ghostbuster: github.com/vivek3141/ghostbuster
  - DeTeCtive: github.com/heyongxin233/DeTeCtive
  - desklib/ai-text-detector-v1.01 on Hugging Face (reported high on RAID in 2025; unverified)
  - SSL_Anti-spoofing (XLS-R + AASIST): github.com/TakHemlata/SSL_Anti-spoofing
  - AASIST: github.com/clovaai/aasist
  - MLAAD: deepfake-total.com/mlaad
  - SONICS SpecTTTra checkpoints: huggingface.co/awsaf49
  - IndoBERT: huggingface.co/indobenchmark

### Inferences
- **Recommended text pipeline:**
  1. Fixed normalization: NFKC, strip zero-width characters and homoglyphs, record markdown stripping.
  2. Sentence segmentation.
  3. Three parallel scorers: (a) Binoculars, or Fast-DetectGPT with a multilingual base/instruct pair; (b) linear probe on mid-layer activations of a multilingual 7–8B LLM; (c) fine-tuned mDeBERTa-v3/XLM-R classifier trained with paraphrase and humanizer augmentation. Optionally add (d) a WaveDetect-style wavelet CNN.
  4. A logistic-regression fusion layer, calibrated per language and register to TPR@1%FPR on held-out human text.
  5. Change-point segmentation and a ternary output (human / AI-assisted / AI).
  6. Abstain ("inconclusive") under about 150 tokens or for low-confidence segments.
- **Recommended code pipeline:** ModernBERT/UniXcoder classifier on Droid + AICD, plus stylometry and a code-LM Binoculars score. Calibrate per language and retrain quarterly.
- **Recommended speech pipeline:** XLS-R-1B/2B or WavLM-Large/XEUS with an AASIST/MHFA head. Train on diverse and codec-augmented data, add frame-level localization, and fuse 2–3 front ends. Report EER and minDCF on ITW, ASVspoof 5 and an in-house set of recent commercial TTS, including Indonesian.
- **Recommended music pipeline:** scale-invariant fakeprint plus an embedding classifier, with continual enrollment of new generators.

### Gaps
- Licenses and current maintenance status of the repos above were not checked this session.
- No ready-to-use Indonesian AI-text detector checkpoint was found.
