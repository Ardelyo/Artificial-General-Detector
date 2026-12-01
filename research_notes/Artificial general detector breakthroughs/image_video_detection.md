# Generalizable Passive Detection of AI-Generated Images and Videos (2025–2026 breakthroughs and in-the-wild reality)

Scope note: research date 2026-12-01. Every number below comes from the cited paper's own tables or text, read through alphaXiv full text or reports. Papers use different protocols: balanced accuracy (BAcc) at a fixed 0.5 threshold, AUROC, AP, or mean accuracy. They also use different training sets (GenImage SD1.4, ProGAN, B-Free data, and others). Numbers from different papers are therefore NOT directly comparable unless the same table reports them. Several 2026 papers re-report baselines from other papers' tables ("published scores"), so the same baseline can show different numbers in different papers. Code links are given only where the paper itself shows them.

---

## 1. Foundation-model feature approaches (UnivFD, DINOv2/v3 probes, ARA, intermediate layers, ReMoT, TAP, RINE, C2P-CLIP): why do frozen features generalize?

### Takeaway
The biggest 2025–2026 shift is that a frozen modern vision foundation model (VFM) plus a tiny head beats almost every specialized forensic detector in the wild. DINOv3 (self-supervised) and Perception Encoder / MetaCLIP-2 (vision-language) lead. Frozen features generalize because they model the manifold of *real* images well, so fakes stand out as departures from it. This "real-centric manifold" view comes from ARA (2608.15196). Part of the vision-language models' advantage, however, comes from having seen synthetic web images during pretraining (2509.12995). The best 2026 methods *read out* frozen features from several layers and views, or adapt them under a regularizer. Naive fine-tuning hurts generalization.

### Cited Findings
- **Modern VFM linear probes beat specialized detectors.** Setup: a linear classifier on frozen [CLS] features, trained on GenImage SD1.4 only, with no augmentation. Modern VFMs (PE, MetaCLIP-2, DINOv3) score above 90% on Chameleon, a margin of more than 20 points over specialized detectors. DINOv3 reaches 96.4% on WildRF and PE reaches 97.1% on CommunityAI. Specialized detectors that hit about 97% on GenImage (e.g. PPL 97.2%) collapse in the wild, with fake accuracy near zero. — [Zhou et al., "Brought a Gun to a Knife Fight", arXiv 2509.12995](https://arxiv.org/abs/2509.12995)
- **Pretraining data exposure caveat.** On WebAIG-25, a "verifiably unseen" set (r/midjourney images posted after model cut-offs plus private campus photos), most modern VFMs drop significantly. DINOv3 is the exception at 94.5% average accuracy. The authors attribute VLM success partly to exposure to synthetic media during pretraining. Modern VLMs (MetaCLIP-2, PE) align fake images with text concepts such as "AI generated" or "midjourney_images"; older CLIP and SigLIP do not. — [arXiv 2509.12995](https://arxiv.org/abs/2509.12995)
- **Why frozen DINOv3 works ("real-centric manifold").** Base model: a DINOv3-7B linear probe trained on GenImage. Cutting *real* training images to 1% drops in-the-wild average accuracy from 93.37% to 53.18%. Cutting *fake* images to 1% leaves 90.13%. The model's notion of authenticity is anchored on real images. — [ARA, Choi, Lee, Cozzolino, Verdoliva, Woo, arXiv 2608.15196](https://arxiv.org/abs/2608.15196)
- **"Semantic bottleneck" in the final layer.** On domain-consistent AlignedGenImage, where only pixel artifacts differ, linear heads per DINOv3-7B layer score: h30 95.85%, h20 95.56%, h40 (final) 89.04%, h10 84.23%. Low-level artifact cues are strongest in intermediate layers and get suppressed toward the final layer. — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196)
- **ARA (Anchor-Regularized Adaptation).** Method: LoRA on DINOv3-7B plus a frozen linear "anchor" classifier loss (L = L_main + λ·L_anchor), trained on GenImage fakes mixed 50/50 with VAE-reconstructed aligned fakes.
  - In-the-wild average BAcc (Chameleon, WildRF, SynthWildX, AIGIBench, B-Free-Viral): 96.9%, vs. 93.4% for the frozen linear probe and 92.7% for naive LoRA.
  - Same 5 sets: AUROC 99.3%, EER 2.7%, FPR@95%TPR 1.9%.
  - AIGCDetect 98.5% BAcc; Synthbuster 98.5%.
  - Backbone scale matters. Wild average for linear probe / ARA: 7B 93.4 / 96.9; H+ 87.5 / 93.2; L 78.6 / 91.4; B 73.3 / 63.5.
  - Under B-Free's JPEG, resize and blur protocol on Synthbuster, average BAcc rises from 93.96% (probe) to 97.77% (ARA).
  - Code link not found in the pages read.
  — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196)
- **Same-table baselines (ARA, AIGCDetect avg BAcc):** NPR 53.1, UnivFD 72.5, FatFormer 85.0, SAFE 50.3, C2P-CLIP 81.4, AIDE 63.6, DRCT 67.1, B-Free 84.7, DDA 81.5, REM 97.9, MIRROR 91.6, ARA 98.5. Synthbuster: UnivFD 67.8, C2P-CLIP 68.5, B-Free 91.8, DDA 94.6, MIRROR 98.1, ARA 98.5. — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196)
- **"Reading, Not Adapting" (ReMoT).** Setup: frozen DINOv3 ViT-L/16, an RGB stream plus a db2 wavelet (DWT) stream with staged joint attention, and learnable fusion queries that read across depth with no writeback. Only **3,074 trainable parameters**. Trained only on GenImage SD1.4.
  - **91.2% average BAcc** over 8 groups: GI-QF96 92.3, AIGCB-QF96 89.1, EvalGEN 96.3, Synthbuster 93.5, Mirage-Test 84.1, Chameleon 90.2, SynthWildX 90.0, WildRF 94.2.
  - Same-table baselines: DDA 85.8, OmniAID 74.7, AlignedForensics 70.1, DRCT 66.4, Effort 65.2, C2P-CLIP 60.7, UnivFD 50.4, NPR 46.1.
  - Ablation: the DINOv3 linear probe gets 84.2. **Adding attention LoRA (r=8) drops it to 70.5**, direct evidence that adaptation hurts.
  - Robustness on Chameleon: 86.3% at JPEG Q60 and 86.4% at blur radius 2.0, keeping about 96% of clean accuracy.
  - Code: https://github.com/yunncheng/ReMoT
  — [Guo, Dong, Gu, arXiv 2611.34719](https://arxiv.org/abs/2611.34719)
- **Intermediate representations, training-free style.** Method: cosine similarity between CLIP ViT-L/14 embeddings of an image and its defocus-blurred copy, taken at a searched intermediate layer (layer 13). No weights are trained.
  - GenImage avg AUROC 0.9296, vs. AIDE 0.8992, NPR 0.8758, RIGID 0.8128, AEROBLADE 0.7473, SPAI 0.7093.
  - Forensics-Small (Community Forensics eval, 4,803 generators) combined AUROC 0.8906, vs. NPR 0.8471, AIDE 0.7989, RIGID 0.6379, AEROBLADE 0.6042.
  - DINOv2 in place of CLIP gives worse results (GenImage 0.8195).
  - No code link seen.
  — [Huang, Chen, Pedapati, Gao, arXiv 2605.04358](https://arxiv.org/abs/2605.04358)
- **TAP (Tunable Attention Pooling over patch tokens).** In a frozen-encoder plus linear-probe benchmark on OpenSDI, PE-Core (ViT-L/14, ViT-G/14) beat CLIP, SigLIP2, DINOv2/v3 and SAM2.1. CLIP-style VFMs beat DINO in that setting.
  - PE-Core-G/14 without TAP set a GenImage SOTA, beating OMAT by 2.5 and AIDE by 10.2 points of mean accuracy.
  - On Chameleon it beat OMAT by more than 29 points of accuracy. TAP added more than 10 points with PE-L.
  - TAP added more than 5 points of accuracy on inpainted images (OpenSDI) over [CLS]-only.
  - Caveat: TAP slightly reduced Midjourney generalization on GenImage.
  - Training used random JPEG (Q30–100) and blur augmentation.
  — [Abdullah, Ebert, Wasenmüller, arXiv 2604.26772](https://arxiv.org/abs/2604.26772)
- **Conflicting evidence on DINO vs CLIP-style backbones.** TAP (OpenSDI) and 2605.04358 find CLIP-style ≥ DINO. 2509.12995 finds DINOv3 the only backbone robust on verifiably unseen data. Data-exposure effects on VLMs could explain the disagreement. — [2604.26772](https://arxiv.org/abs/2604.26772); [2605.04358](https://arxiv.org/abs/2605.04358); [2509.12995](https://arxiv.org/abs/2509.12995)
- **UnivFD, RINE, C2P-CLIP (older CLIP-based methods) are weak in the 2026 in-the-wild tables.**
  - VINA in-the-wild average BAcc: RINE 55.8, FatFormer 53.8, Effort 56.9, vs. B-Free 88.2, DDA 86.8 and MIRROR (DINOv3) 92.0. — [VINA, arXiv 2605.21977](https://arxiv.org/abs/2605.21977)
  - On Mirage-Test, UnivFD averages 25.1% and C2P-CLIP 54.7% (C2P-CLIP is biased toward predicting fake). — [arXiv 2611.34719](https://arxiv.org/abs/2611.34719)

### Inferences
- The "frozen VFM + light readout" family is the clearest breakthrough. Backbone choice and size dominate head design: at ViT-B, DINOv3 probes collapse to about 73% in the wild. For deployment, a ViT-L or larger DINOv3 or PE backbone looks necessary.
- Two complementary signals exist. Final-layer semantics flag deviations from the real-image manifold. Intermediate layers carry pixel-artifact cues. Strong 2026 methods (ARA, ReMoT, 2605.04358) all exploit intermediate or multi-view information without destroying the pretrained geometry.
- Benchmark contamination is a live risk for VLM-based detectors. Any evaluation should include post-cutoff fakes and private real photos, as WebAIG-25 does.

### Gaps
- Head-to-head of ARA vs ReMoT under one protocol: none found. ARA uses DINOv3-7B; ReMoT uses ViT-L.
- ARA's code link and TPR at 1% FPR: not found in the pages read. Only FPR95 = 1.9% and EER are reported.
- RINE's and C2P-CLIP's own original numbers were not re-verified. Only later papers' re-reported numbers are cited.

---

## 2. Data-alignment and bias-removal: B-Free, format/JPEG/resize bias, Community Forensics. Does training on many generators help?

### Takeaway
Format, JPEG and resizing shortcuts are real, and removing them was the 2025 breakthrough. B-Free (CVPR 2025) self-regenerates real COCO images with SD2.1 inpainting, adds aggressive inpainting augmentation, and fine-tunes DINOv2+registers end-to-end at native resolution. It became the most robust non-MLLM visual detector on the hardest 2026 in-the-wild set (WildAIGC-Bench). Generator diversity also helps: Community Forensics shows mAP growing roughly logarithmically with the number of generators. Diversity still does not solve circulating in-the-wild fakes. Up-to-date generators in the training data matter a lot (DailyBench, AIGI-26).

### Cited Findings
- **B-Free method.** 51,517 MS-COCO real images. Each is regenerated by SD2.1 inpainting with an empty mask, so fake and real share content and format pipeline. Augmentations "inpainted / inpainted+ / inpainted++" give 309,102 fakes. Backbone: DINOv2+registers, fine-tuned end-to-end (better than linear probing), on 504×504 crops with no resizing; inference averages multiple crops. Code: grip-unina.github.io/B-Free/. — [Guillaro et al., B-Free, CVPR 2025, arXiv 2412.17671](https://arxiv.org/abs/2412.17671)
- **B-Free ablation results.**
  - Content alignment (self-conditioned vs text-driven generation) gives about +20% balanced accuracy.
  - Self-conditioned + inpainted++ lifts average BAcc from 81.4% to 96.4% over unseen generators.
  - The B-Free dataset alone raises RINE from 65% (ProGAN data) to 83.2% BAcc.
  - B-Free beats the second-best method by +20.7% average BAcc across 27 generators.
  - On viral images re-posted over 100 days it stays around 92% accuracy, while most competitors fall below 70%.
  — [arXiv 2412.17671](https://arxiv.org/abs/2412.17671)
- **B-Free in independent 2026 evaluations.**
  - WildAIGC-Bench: best BAcc among the 10 visual detectors (66.60%) and best AUROC (74.74%), with FPR 3.13%.
  - External means in the same paper: Synthbuster 96.97, SynthWildX 95.63, WildRF 92.80, ITW-SM 89.73, Chameleon 76.59, RRDataset 71.92.
  — [WildAIGC-Bench, arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **Format / JPEG bias.** ARA and ReMoT cite Grommelt et al. as exposing real/fake format misalignment in GenImage. ReMoT and DDA therefore evaluate on "GI-QF96 / AIGCB-QF96", where synthetic images are JPEG-compressed at Q96 to remove format bias. AIGI-26 re-encodes every image (real and fake) as JPEG Q100 4:2:0 and strips EXIF, ICC and XMP metadata to remove "class-dependent format and metadata differences". — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196); [arXiv 2611.34719](https://arxiv.org/abs/2611.34719); [AIGI-26, arXiv 2611.30236](https://arxiv.org/abs/2611.30236)
- **Format bias is relevant to the user's audit.** The finding that "handcrafted ELA/FFT/SRM track file format" matches the field's diagnosis that misaligned real (JPEG) vs fake (PNG) training data teaches shortcuts. — [B-Free, arXiv 2412.17671](https://arxiv.org/abs/2412.17671)
- **Alignment is not always necessary with strong backbones.** A frozen DINOv3 probe trained on misaligned GenImage beats several aligned frameworks. ARA shows that combining misaligned and aligned data under an anchor regularizer is best (96.9 vs 93.4 wild BAcc). — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196)
- **Community Forensics.**
  - About 9M synthetic images from 4,793 generators: 4,763 Hugging Face diffusion models, 19 hand-picked open models, 11 commercial models. 73% are latent diffusion models.
  - mAP rises roughly logarithmically with the number of training generators.
  - At a fixed image budget, 1,000 random models beat 10 popular models.
  - End-to-end training beats frozen backbones.
  - Semantic alignment "may not be as critical as previously thought".
  - The authors caution that their detectors are not meant for direct in-the-wild deployment.
  — [Park & Owens, Community Forensics, CVPR 2025, arXiv 2411.04125](https://arxiv.org/abs/2411.04125)
- **Fresh generator data matters.**
  - DailyBench: training on modern-generator data (Qwen-Image-Train) raises FakeBench accuracy of UniFD from 49.78% to 78.95% and LTD from 56.04% to 92.77%. FPD reaches 95.99%. — [DailyBench, arXiv 2607.24016](https://arxiv.org/abs/2607.24016)
  - AIGI-26: most of 15 official pretrained detectors score near chance on 26 recent generators (AP ≤ 59.2%). Retraining on a 5% split (12,660 images) lifts them, e.g. AIDE 49.7 → 87.1% accuracy. — [arXiv 2611.30236](https://arxiv.org/abs/2611.30236)
- **DDA (NeurIPS 2025) is the other leading alignment method** (pixel- and frequency-domain real/fake alignment).
  - ReMoT table: 85.8% 8-group average, but 55.7% on Mirage-Test. — [arXiv 2611.34719](https://arxiv.org/abs/2611.34719)
  - WildAIGC: 64.60% BAcc, AUROC 69.25. — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)

### Inferences
- The training set needs three things: (a) format- and pipeline-matched real/fake pairs (B-Free-style self-reconstruction or VAE reconstruction), (b) many and recent generators (Community Forensics-style breadth plus 2025–2026 commercial models), and (c) local-edit and inpainting fakes. Alignment alone (B-Free, DDA) and breadth alone (Community Forensics) each fall short of SOTA in the wild.
- Even B-Free reaches only 36% recall at 3% FPR on WildAIGC-Bench. Bias removal is necessary but not sufficient.

### Gaps
- Community Forensics' exact mAP numbers were not extracted (only figure descriptions).
- No study found that trains B-Free-style aligned data on DINOv3-7B with Community Forensics breadth combined.

---

## 3. Low-level and reconstruction methods (NPR, DIRE, AEROBLADE, LaRE², ZED, SPAI, RED, SlopeGuard) and test-time adaptation (DEDCA)

### Takeaway
Pure low-level and reconstruction detectors (NPR, DIRE, AEROBLADE, SPAI) generalize poorly to new generators and in-the-wild data in every 2026 comparison. DIRE's 99.9% in-domain accuracy collapses to around 50% out of domain. Newer hybrids that fuse low-level or reconstruction cues *with frozen CLIP/semantic features* report strong averages: RED 92.5% accuracy across 6 sets, SlopeGuard 85.1% on AIGIBench, DEDCA 92.0% on GenImage. These are self-reported and mostly not tested on the hardest in-the-wild sets. Low-level cues are best treated as complementary signals, not the backbone.

### Cited Findings
- **RED (Reconstruction Evolution Dynamics).** Method: a frozen multiscale VQ-VAE reconstruction trajectory, embedded in frozen CLIP. Stage weights are learned from a frozen VAR model's per-scale token negative log-likelihood (NLL).
  - 6-set average **ACC 92.5% / AP 97.5%** over GenImage, ARForensics, EvalGEN, Qwen-Image-Bench (18 generators), Chameleon and GPT-Image-2-Twitter. Per set: Chameleon 90.7 / 97.1; GPT-Image-2-Twitter 86.5 / 94.2.
  - Same-table baselines: **DIRE 99.9% on GenImage but 50.0% on Chameleon and 50.4% on G2-T (67.3 avg)**; NPR 64.5 avg; DRCT 77.5; DDA 72.7; UnivFD 88.6; Veritas (MLLM) 88.6.
  - Code "upon acceptance".
  — [Mu et al., arXiv 2609.36822](https://arxiv.org/abs/2609.36822)
- **SlopeGuard.** Method: the radial spectral slope (global spectral decay) as a token fused with LoRA-adapted CLIP features, plus slope-guided patch views and prior preservation. Mean accuracy: AIGCDetectBench 97.5%, GenImage 97.8%, AIGIBench 85.1%. Reported as competitive under blur, crop, JPEG and noise. The authors find slope differences are "systematic but generator-dependent", so "insufficient as a standalone decision criterion". — [Fu et al., arXiv 2611.22727](https://arxiv.org/abs/2611.22727)
- **DEDCA (test-time adaptation).** Method: a dual-evidence detector (CLIP semantic evidence plus shuffled-entropy and residual trace evidence) with a reliability gate. Disagreement between the two streams serves as an unlabeled TTA signal.
  - GenImage average ACC **92.02 ± 0.68%**; +5.6 ACC / +4.4 AP vs. no TTA.
  - Under post-processing: average ACC/AP 88.1% / 96.6%, with the average ACC drop cut from 6.6 to 3.9.
  - Evaluated on GenImage only (per the abstract).
  — [Tan et al., arXiv 2611.16307](https://arxiv.org/abs/2611.16307)
- **AEROBLADE and SPAI.** On GenImage AUROC: AEROBLADE 0.7473, SPAI 0.7093 (SPAI trained on LDM data). On Forensics-Small: AEROBLADE 0.6042, SPAI 0.6937. — [arXiv 2605.04358](https://arxiv.org/abs/2605.04358)
- **NPR.**
  - Near chance in many 2026 tables: AIGCDetect 53.1, Synthbuster 50.0, wild average 55.9. — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196); [arXiv 2605.21977](https://arxiv.org/abs/2605.21977)
  - On AIGI-26 with official weights: 51.8% accuracy. — [arXiv 2611.30236](https://arxiv.org/abs/2611.30236)
  - NPR's AUC drops from 92.17% on images to 55.38% on video frames. — [FakeI2V-Bench, arXiv 2608.03096](https://arxiv.org/abs/2608.03096)
- **MAFDNet (AIGI-26), handcrafted-operator style.** Fixed forensic operators (texture, local prediction, resampling, chroma) plus a Fourier magnitude/phase radial-directional branch, with 1.04M parameters. Trained on AIGI-26, it scores 88.5% accuracy / 94.9% AP on the 240,540-image test set. Cross-dataset transfer to DailyBench is weak: FLUX.2 59.8% accuracy, Nano Banana 2 62.8% accuracy / 49.4% AP. Handcrafted filters reach high in-distribution accuracy but transfer poorly. — [arXiv 2611.30236](https://arxiv.org/abs/2611.30236)
- **LTD (CVPR 2026, inter-layer latent transition) on AIGI-26 (retrained):** 87.1% accuracy / 93.8% AP. When trained on AIGI-26 and tested on DailyBench, it is near chance (e.g. GPT-Image-2 46.7% accuracy). — [arXiv 2611.30236](https://arxiv.org/abs/2611.30236)

### Inferences
- In-distribution accuracy is not evidence of generalization for this family. DIRE, MAFDNet and LTD all show strong in-domain results and collapse cross-domain.
- The low-level methods that hold up in 2026 all sit on a frozen CLIP/VFM backbone (RED, SlopeGuard, DEDCA, ReMoT's DWT stream). This is consistent with the prototype audit: standalone ELA, FFT or SRM tracks format, not origin.

### Gaps
- ZED (zero-shot entropy detector) and LaRE²: no 2026 head-to-head numbers were retrieved in this session. Treat them as unverified.
- RED, SlopeGuard and DEDCA have not been evaluated on WildAIGC-Bench, Deepfake-Eval-2024 or similar hard in-the-wild sets.
- No TPR@low-FPR figures for these methods.

---

## 4. In-the-wild reality checks: WildAIGC-Bench, AIGI-26, DailyBench, Chameleon, Deepfake-Eval-2024

### Takeaway
Performance drops sharply on real circulating content. On WildAIGC-Bench (600 human-verified circulating fakes or edits, 638 real photos), the best visual detector (B-Free) reaches only 66.6% BAcc and 74.7% AUROC. General MLLMs do best (Gemini-3.8-Flash 79.2% BAcc), largely by reading watermarks and context. On Deepfake-Eval-2024, off-the-shelf open-source models top out at AUC 0.58: average AUC drops of 50% for video, 48% for audio and 45% for images. No commercial detector reached 90% accuracy. Detectors that score 97–99% on curated or older "in-the-wild" sets (PE-518, OmniAID) lose 25–45 points on genuinely circulating fakes.

### Cited Findings
- **WildAIGC-Bench (Ant Group / SJTU, Oct 2026) composition.** 600 AI-generated or edited images (487 source pages, 162 hostnames) and 638 credited real photos. Collection is event-driven from news, fact-checks and social posts, with human verification and no detector-based filtering. 20 edit–original pairs. Dataset: https://github.com/YuZijian/WildAIGC-Bench — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **WildAIGC-Bench, visual detectors (processed-input recall / FPR / BAcc):**

  | Detector | Recall | FPR | BAcc |
  |---|---|---|---|
  | B-Free | 36.33 | 3.13 | 66.60 |
  | DDA | 37.67 | 8.46 | 64.60 |
  | OmniAID | 30.83 | 5.80 | 62.52 |
  | PE-518 | 22.83 | 1.72 | 60.55 |
  | DRCT | | | 57.78 |
  | PE-336 | | | 55.94 |
  | AIDE | | | 54.48 |
  | Effort | | | 53.66 |
  | CO-SPY | | | 53.51 |
  | PGC | | | 50.46 |

  — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **WildAIGC-Bench, MLLMs (BAcc):**
  - General MLLMs: Gemini-3.8-Flash 79.22 (FPR 1.57%), Kimi-K3 77.10, DeepSeek-V4.1-Flash 75.77, GLM-5.3-Flash 72.54, Qwen3.8-27B 71.06, GPT-5.6-sol 69.39.
  - Forensic MLLMs: UniGenDet 67.72, Veritas++ 66.10, FakeVLM 58.49 (FPR 49.53%).
  — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **WildAIGC-Bench transfer gaps (AUROC, external mean → Wild):** PE-336 97.49 → 52.08 (−45.4); PE-518 98.60 → 56.64; PGC 83.80 → 46.31; OmniAID 96.83 → 72.09; B-Free 92.28 → 74.74; DDA 92.07 → 69.25. All 10 visual detectors lose BAcc vs their own external means. On 37% of AI images, at least 75% of the 24 detector configurations predict "real". — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **WildAIGC-Bench complementarity and edits.** Of 94 AI images missed by *all* visual detectors, Gemini catches 45. B-Free catches 79 of Gemini's misses. On 17 of 20 edit–original pairs, a majority of detectors accept both the original and the edit. GPT cited a visible Sora watermark to reject a post but accepted the cropped image. — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **External benchmarks inside WildAIGC (BAcc).**
  - Chameleon: OmniAID 93.72, PE-518 90.92, DeepVRM 91.30, B-Free 76.59, DDA 82.41.
  - RRDataset (recapture): PE-518 90.69, OmniAID 84.94, B-Free 71.92.
  — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **AIGI-26 (Nov 2026).** 253,200 images: 126,600 fake from 26 generators released 2025–2026 (e.g. GPT-Image-2, Nano Banana Pro/2, Seedream 4.5, Midjourney V7, FLUX.2 klein, Qwen-Image 3.0, Hunyuan 3.0), with content-matched LAION reals.
  - 15 official pretrained detectors score around 50% accuracy, AP ≤ 59.2%. AIDE, SAFE and BSF have ≤0.2% fake accuracy.
  - After retraining on a 5% split: MAFDNet 88.5 / 94.9 AP, AIDE 87.1 / 94.5, LTD 87.1 / 93.8, CNND 84.8 / 92.2, IAPL 82.8, UnivFD 78.5 / 85.7, NPR 70.5.
  - Code and data: https://github.com/Dingding250/AIGI-26
  — [arXiv 2611.30236](https://arxiv.org/abs/2611.30236)
- **DailyBench (People's Daily Online et al., 2026).** About 140K images. FakeBench uses 7 modern text-to-image models: SD3.5-L, FLUX.1/2, Qwen-Image-2512, Z-Image, Nano Banana 2, GPT-Image-2. ManipulationBench covers inpainting and editing (FLUX-Fill, Qwen-Image-Edit, Step1X-Edit, Nano Banana 2, GPT-Image-2).
  - Detectors at 91–96% BAcc on GenImage drop to 60–76% on FakeBench and 54–66% on ManipulationBench.
  - FPD (DINOv3-L + LoRA, [CLS] plus mean-token features, fake-preference sampling) scores 76.78% on FakeBench vs DINO-Det (DINOv3-7B probe) 76.50% and PROBE 70.60%.
  - Trained on Qwen-Image-Train: FakeBench 95.99%, but ManipulationBench stays around 50%. In-the-wild average 85.00%, beating B-Free by 20.52 and DINO-Det by 13.40 points.
  — [arXiv 2607.24016](https://arxiv.org/abs/2607.24016)
- **Chameleon (from AIDE, ICLR 2025).** Used by every 2026 paper. Best reported BAcc in the sources read: ReMoT 90.2 (trained on SD1.4), MIRROR 90.7, VINA 91.4, OmniAID 93.72 (WildAIGC eval), and modern VFM probes above 90% (2509.12995). — [arXiv 2611.34719](https://arxiv.org/abs/2611.34719); [arXiv 2605.21977](https://arxiv.org/abs/2605.21977); [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **Deepfake-Eval-2024 (TrueMedia.org et al.).** In-the-wild content from 2024: 45.1 h video, 56.5 h audio, 1,975 images, 88 websites, 52 languages. Face-containing content only.
  - Best open-source AUC is 0.58. Average AUC drops vs. original benchmarks: video −50%, audio −48%, image −45%.
  - Fine-tuning on 60% of the set raises AUC by 57.6% (video), 80.6% (audio) and 4.5% (image). Peak accuracy after fine-tuning: video 0.75, audio 0.86, image 0.63.
  - The best commercial models beat open-source ones, but none reached 90% accuracy.
  - Hard cases: diffusion videos (−21.3% accuracy), selective or non-facial manipulations (−31% / −17.4%), images with text overlays (−9%).
  — [Chandra et al., arXiv 2503.02857](https://arxiv.org/abs/2503.02857)

### Inferences
- "In-the-wild" benchmarks built from AI-art communities (Chameleon, CommunityAI) are now close to saturated (above 90%) and overstate real-world readiness. WildAIGC-Bench and Deepfake-Eval-2024 are the realistic yardsticks. A production system should target low-FPR operation: B-Free reaches 36% recall at about 3% FPR, PE-518 23% recall at 1.7% FPR.
- MLLM context and watermark reasoning is complementary to pixel detectors. Fusing the two (e.g. B-Free + Gemini) recovers many misses, but MLLMs are sensitive to crops and prompts.

### Gaps
- TPR@1% FPR is not reported on WildAIGC-Bench; it can only be approximated from the FPR and recall columns.
- ARA and ReMoT have not been evaluated on WildAIGC-Bench or Deepfake-Eval-2024. Their wild numbers come from Chameleon, WildRF, SynthWildX and AIGIBench.

---

## 5. Localization and partial edits: TruFor, IML-ViT, inpainting detection, patch-wise supervision ("Look Closer")

### Takeaway
Local edits and inpainting are the largest unsolved failure mode. DailyBench ManipulationBench stays around 50% even with modern training data. On WildAIGC, 17 of 20 edit–original pairs fool a majority of detectors. Patch-level evidence helps: "Look Closer" patch-wise supervision, TAP's patch-token pooling (+5 points on inpainted images), and B-Free's inpainting augmentation all improve partial-edit detection.

### Cited Findings
- **Look Closer: Patch-wise Supervision (PWS).** A shared backbone classifies explicit crops; each crop gets its own loss, and probabilities are averaged only at inference.
  - On GenImage, PWS beats whole-image training on all 4 backbones (e.g. ResNet-50 89.35% accuracy, 95.11 AP).
  - On AIGCD under processing (Swin-T): clean 93.43 → JPEG 80.71 / downsample 86.83 / blur 87.18, vs. AIDE 75.54 / – / 81.88 and UnivFD 74.25 / 70.87 / 72.98.
  - Chameleon is weak: 63.0–67.1% BAcc (synthetic-class accuracy only 27–38%).
  - Authors' caveat: some checkpoints were selected on target data, so unbiased cross-generator conclusions are limited.
  - Code: https://github.com/LF-Jade/look-closer
  — [Zhang et al., arXiv 2609.37937](https://arxiv.org/abs/2609.37937)
- **DailyBench ManipulationBench.** Detectors struggle most with FLUX-Fill inpainting. B-Free, PROBE and DDA do relatively better, plausibly because of their inpainting or mixing augmentation. Training only on fully generated images does not transfer to local edits (around 50%). — [arXiv 2607.24016](https://arxiv.org/abs/2607.24016)
- **TAP patch tokens.** More than 5 points (PE-L) and 3 points (PE-G) of mean accuracy gain on inpainted images in OpenSDI vs [CLS]-only, and SOTA on OpenSDI (+4 F1 over DualSight). — [arXiv 2604.26772](https://arxiv.org/abs/2604.26772)
- **Weakly supervised fake-region localization.** WildAIGC cites "Less supervision, better generalization: weakly supervised fake region localization in diffusion-edited images" (arXiv 2609.36882), plus PatchHead (arXiv 2608.09223) and SIDA / So-Fake (social-media detection, localization and explanation). — [arXiv 2610.28087 references](https://arxiv.org/abs/2610.28087)

### Inferences
- An "artificial general detector" needs a patch-level or localization head, not just image-level classification. Training data must include inpainting and edits (B-Free-style, DailyBench-style).

### Gaps
- TruFor (CVPR 2023) and IML-ViT: no 2025–2026 numbers on AI-inpainting benchmarks were retrieved in this session. Their status relative to new methods is unverified.
- No pixel-level F1/IoU numbers for modern editors (Nano Banana, GPT-Image-2 edits) were found.

---

## 6. Video: generative video detection, unified image+video, explainable artifacts, FakeI2V-Bench, crisis-event evaluation, face and audio-visual deepfakes

### Takeaway
State-of-the-art image detectors collapse on video frames because codec, color conversion, resizing and motion blur shift the input. Joint image+video training (VINA) fixes this: 90.4% video, 94.1% image and 92.9% in-the-wild accuracy. Adapted image detectors with learned frame aggregation (FakeI2V-Bench's IV-Bridge: RINE-IV 93.80% AUC) beat dedicated video detectors (best FTCN 79.99% AUC). On realistic crisis-event image-to-video fakes (RA-Bench), everything is near chance: traditional detectors average 43.9–57.3% AUC, and the best MLLM (Gemini-3.1-Pro) reaches 63.4% BAcc. Social re-encoding pushes fine-tuned MLLM fake recall from 46.0% to 1.4%.

### Cited Findings
- **VINA (Video as Natural Augmentation).** SOTA image detectors "collapse when applied to frames extracted from videos". The gap comes from video processing shifts (color conversion, codec compression, resizing, blur) plus video-generator fingerprints.
  - Method: VINA trains jointly on images and video frames with a cross-modal supervised contrastive loss.
  - Results across 14 benchmarks: **90.4% average accuracy on video, 94.1% on image and 92.9% on in-the-wild sets**, using one middle frame at inference.
  - In-the-wild BAcc table: VINA (140k+DDA) 92.9 avg, Chameleon 91.4, RRDataset 82.7. Same table: MIRROR 92.0, B-Free 88.2, DDA 86.8, CO-SPY 73.3, WaveRep 74.7, RINE 55.8, NPR 55.9.
  - Video-only training mixtures (140k+GenVideo) do not improve generalization.
  - No code link seen.
  — [Li et al., arXiv 2605.21977](https://arxiv.org/abs/2605.21977)
- **FakeI2V-Bench.** 97,548 videos from Celeb-DF v2, DFD, GenVideo (20 video generators, Sora included) and GenVidBench.
  - Video-level detectors, mean AUC: FTCN 79.99 (DFD 95.34). DeMamba 93.66 on GenVideo but around 50% on face datasets. Face-focused and general detectors do not cross domains. AltFreezing, LAA-Net, UIA-ViT, MM-Det, VGMShield and D3 were also evaluated.
  - Naive image detectors on frames: the best (UniFD) reaches 71.78% AUC.
  - IV-Bridge (video-frame fine-tuning plus Random-Forest multi-mode aggregation of avg/max/min/median/var): RINE-IV 93.80 AUC / 97.63 AP; 11 of 12 adapted image detectors beat FTCN; CoDE-IV 99.56 AUC on GenVidBench.
  - Sora is the hardest generator (mean AUC 72.76).
  - With only 20% of frames forged, Patch-IV keeps 77.15 AUC.
  — [Li et al., arXiv 2608.03096](https://arxiv.org/abs/2608.03096)
- **Crisis-event video (RA-Bench).** 1,830 real crisis clips paired with 16,056 image-to-video fakes from 9 generators (Wan2.2, LTX, Kling, Seedance2.0, Runway, Hailuo, and others), first-frame conditioned, everything re-encoded as H.264 CRF17.
  - Traditional detectors (CNNSpot, NPR, UnivFD, ForgeLens, DeCoF, D3, ReStraV): AUC drops from 67.6–98.6% (public references) to 43.9–57.3%.
  - Gemini-3.1-Pro: 63.4% BAcc, ranging from 54.3% (Seedance2.0) to 74.5% (LTX).
  - Skyra-SFT/RL: 68.5–69.5% BAcc, but 54.4–54.9% when timestamps are replaced by frame indices (shortcut). BusterX++ fake recall is only 4.1–9.1%.
  - Humans catch 60.3% of fakes (52.9% for closed-source generators) and flag 22.8% of real videos as fake.
  - On the HumanProof subset (633 fakes all humans called real), traditional detectors average 47.5% AUC.
  - LastMile dissemination (transcode, 0.5× downsample, 8 fps, news badge): fine-tuned MLLM fake recall falls from 46.0% to 1.4%; traditional AUC from 51.4 to 47.3.
  — [Liang, Ma, Zhou et al., arXiv 2608.14391](https://arxiv.org/abs/2608.14391)
- **Verus-Insight (Peking Univ. + Kling Team).** An MLLM artifact detector (Qwen3-VL-8B base) trained with human-anchored full-process supervision (inspection planning, evidence verification, evidence aggregation).
  - Video BAcc: RewardData 94.79 (base 48.81), Verus-Bench 89.06 (base 66.67), Artifact-Bench T1 66.60, ViF-Bench 60.51.
  - Comparisons: VideoVeritas 91.12 / 79.17; GPT-5.5 93.81 / 89.06; Gemini-3.6-Flash 90.52 / 88.02.
  - Artifact-finding F1 is still low: 15.97 on Verus-Bench, 35.42 on RewardData.
  - Paper lists homepage, code, model and dataset (URLs not extracted).
  — [Zhang et al., arXiv 2610.30866](https://arxiv.org/abs/2610.30866)
- **Other 2026 video detectors found** (titles and abstracts only, numbers not verified): VAE Rhythm (temporal VAE decoding traces), arXiv 2611.21114; reconstruction-error spatiotemporal evidence, arXiv 2611.26116; MTOR, arXiv 2610.06378; TRACE, arXiv 2609.25775; Temporal Slice Learning ("400× fewer FLOPs"), arXiv 2610.35148; VidForensics-M1, arXiv 2608.11201. — [alphaXiv discovery results](https://www.alphaxiv.org/abs/2611.21114)
- **Face deepfakes.** Deepfake-Eval-2024 shows face detectors (e.g. GenConViT) failing on 2024 content. Fine-tuned GenConViT reaches 75% video accuracy. — [arXiv 2503.02857](https://arxiv.org/abs/2503.02857)

### Inferences
- For video, the most practical recipe is a strong image detector trained with video frames as augmentation (VINA), applied per frame with a learned aggregator (IV-Bridge style). Dedicated temporal architectures (DeMamba, FTCN) generalize worse across domains.
- Image-to-video conditioned on a real first frame plus social re-encoding is the realistic threat model, and current detectors fail on it. Provenance and watermark signals (C2PA, SynthID) plus context reasoning must complement passive detection.

### Gaps
- DIVID, AIGVDet, LipForensics and AltFreezing standalone numbers: not retrieved (AltFreezing is only listed among FakeI2V's evaluated detectors).
- Audio-visual (AV-Deepfake1M, FakeAVCeleb): no 2025–2026 sources retrieved in this session.

---

## 7. Document images (arXiv 2609.14352)

### Takeaway
Natural-image detectors degrade on AI-generated document images: mean AUC drops by 7.15% on the controlled AIGDoc-Pilot set, and the best original detector (PROBE) reaches only 76.7% average AUC on AIGDoc. Text-dense regions carry stronger evidence. A text-density-guided PE-LoRA variant reaches 84.2% AUC.

### Cited Findings
- On AIGDoc-Pilot, existing detectors' mean AUC drops by 7.15% on document images vs. natural photos. Generation artifacts are spatially inconsistent across regions, and text density strongly affects separability. — [Fu et al., "Beyond Natural Images", arXiv 2609.14352](https://arxiv.org/abs/2609.14352)
- On AIGDoc (real documents plus fakes from several generation and editing models), PROBE has the highest average AUC among original detectors (76.7%). The text-density-guided PE-LoRA† reaches 84.2% (+9.4 over PE-LoRA). Born-digital editing is especially hard. Code and data "upon acceptance". — [arXiv 2609.14352](https://arxiv.org/abs/2609.14352)
- Related work: TextFake (text-rich image benchmark), arXiv 2606.01050, cited in 2609.14352. — [arXiv 2609.14352](https://arxiv.org/abs/2609.14352)

### Inferences
- Documents, receipts and screenshots need dedicated training data and text-region-aware patch sampling. The general detector should route text-heavy images to a document-specialized head.

### Gaps
- No TPR@low-FPR numbers; the code and data are not yet released.

---

## 8. Single most promising "breakthrough recipe" (late 2026), with code links

### Takeaway
No single published method has been shown to win on the hardest wild set (WildAIGC-Bench). The best-supported recipe combines the 2025–2026 findings: (1) a large frozen self-supervised backbone (DINOv3, ViT-L or larger, ideally 7B / H+); (2) multi-layer, multi-view readout (ReMoT) or anchor-regularized LoRA (ARA) instead of naive fine-tuning; (3) bias-free, format-matched training data (B-Free / VAE-reconstruction alignment) mixed with misaligned data, recent generators and inpainting edits; (4) native-resolution multi-crop or patch inference; (5) video frames as augmentation for video; (6) threshold calibration at low FPR, and fusion with MLLM context and watermark checks for circulating content. This recipe is a synthesis (inference), not one paper's result.

### Cited Findings
- **Backbone.** A frozen DINOv3 linear probe is a SOTA-level baseline. DINOv3 alone held up on verifiably unseen data (94.5%). — [arXiv 2509.12995](https://arxiv.org/abs/2509.12995)
- **Readout and adaptation.**
  - ReMoT: frozen DINOv3-L, RGB + DWT, 3,074 trainable parameters, 91.2% over 8 groups; LoRA lowers it to 70.5%. Code: https://github.com/yunncheng/ReMoT — [arXiv 2611.34719](https://arxiv.org/abs/2611.34719)
  - ARA: DINOv3-7B, 96.9% wild BAcc, AUROC 99.3, FPR95 1.9%. — [arXiv 2608.15196](https://arxiv.org/abs/2608.15196)
- **Data.**
  - B-Free: self-conditioned inpainting regeneration, inpainting augmentation, no resizing, 504-px crops. Code: grip-unina.github.io/B-Free/ — [arXiv 2412.17671](https://arxiv.org/abs/2412.17671)
  - Community Forensics: generator diversity scales performance roughly logarithmically. — [arXiv 2411.04125](https://arxiv.org/abs/2411.04125)
  - DailyBench: modern-generator training data lifts FakeBench to about 96%. — [arXiv 2607.24016](https://arxiv.org/abs/2607.24016)
- **Patch-level.** Look Closer patch-wise supervision (https://github.com/LF-Jade/look-closer) and TAP patch-token pooling help with partial edits. — [arXiv 2609.37937](https://arxiv.org/abs/2609.37937); [arXiv 2604.26772](https://arxiv.org/abs/2604.26772)
- **Video.** VINA joint image+video training (92.9% in the wild, 90.4% video) and IV-Bridge aggregation (RINE-IV 93.8 AUC). — [arXiv 2605.21977](https://arxiv.org/abs/2605.21977); [arXiv 2608.03096](https://arxiv.org/abs/2608.03096)
- **Fusion with MLLMs.** On WildAIGC, Gemini catches 45 of the 94 images all visual detectors miss, and B-Free catches 79 of Gemini's misses. Gemini-3.8-Flash scores 79.22% BAcc at 1.57% FPR. — [arXiv 2610.28087](https://arxiv.org/abs/2610.28087)
- **Evaluation suite to adopt:** WildAIGC-Bench (https://github.com/YuZijian/WildAIGC-Bench), AIGI-26 (https://github.com/Dingding250/AIGI-26), DailyBench (FakeBench + ManipulationBench), Chameleon, SynthWildX, WildRF, RRDataset, Deepfake-Eval-2024 (gated), RA-Bench for video, and AIGDoc for documents. — sources as cited above.

### Inferences
- **Developer recipe (concrete, synthesized):**
  1. Remove all ELA, FFT and SRM decision logic. At most, keep spectral or DWT features as an auxiliary stream into the VFM, as ReMoT and SlopeGuard do.
  2. Backbone: DINOv3 ViT-L/16 frozen (ReMoT setup), or ViT-H+ / 7B if compute allows (ARA shows +5–18 points from scale).
  3. Head: start with a linear probe on [CLS] plus intermediate-layer features (layers at roughly 50–75% depth carry artifact cues). Upgrade to ReMoT-style fusion-query readout, or to ARA-style LoRA with a frozen-anchor loss.
  4. Training data: real photos (diverse, with camera JPEG); self-reconstructed fakes (B-Free / VAE alignment); inpainting and edit fakes; outputs from 2025–2026 generators (FLUX.2, Qwen-Image, GPT-Image, Nano Banana, Seedream); video frames from modern video generators. Match formats by JPEG-compressing fakes at quality distributions like the reals.
  5. Augment with JPEG (Q30–100), resize, blur and noise (TAP and ReMoT recipes). Do not resize at inference: take multi-crop or patch averages, and keep patch maps for localization.
  6. Calibrate the threshold on held-out real photos for a target FPR of 1–3%, and report TPR at that FPR.
  7. For social or news content, fuse with an MLLM verdict and C2PA / SynthID / visible-watermark checks.
  8. Re-train continually: AIGI-26 and DailyBench show official checkpoints going stale within months.
- Expected realistic performance: above 90% BAcc on Chameleon-class sets, but probably 65–80% BAcc on genuinely circulating misinformation (WildAIGC-like). This is an extrapolation from the B-Free and MLLM numbers.

### Gaps
- No paper evaluates this full combination. ARA, ReMoT and VINA each cover parts of it.
- License and compute: DINOv3-7B inference cost and license terms were not checked in this session.
- Adversarial robustness: typographic attacks on VLM detectors are noted (arXiv 2609.39662), but this session did not analyze adversarial attacks on VFM-probe detectors.
