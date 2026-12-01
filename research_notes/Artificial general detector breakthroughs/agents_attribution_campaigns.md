# AGI-Era Detection Beyond Media: Agents, Model Attribution, Fingerprinting and Coordinated Campaigns

Research date: 2026-12-01. Scope: agent/bot detection, conversational/voice AI detection, proof of personhood, model attribution (text and image), model fingerprinting and distillation detection, LLM-driven coordinated inauthentic behaviour, AI-generated papers/reviews and synthetic identities, and breakthrough directions. Items marked **[UNVERIFIED]** were not confirmed by a source fetched in this session (they come from prior knowledge or search snippets only).

## 1. AI agent / browser-agent detection (2025-2026)

### Takeaway
The field has split into two complementary layers: (a) **cryptographic self-identification** for cooperative agents (Cloudflare's Web Bot Auth / signed agents, now an IETF working-group draft; Visa TAP and Google AP2 for commerce), and (b) **passive behavioural and browser fingerprinting** for agents that do not sign. 2026 academic work shows today's browser agents are trivially separable from humans by behaviour (mouse "teleportation", paste-based typing, discrete scroll jumps; F1 about 0.999), while a commercial free-tier bot defence blocked only 1 of 7 agents. CAPTCHAs are now widely treated as broken against multimodal agents.

### Cited Findings
**Cryptographic agent identity (Web Bot Auth / signed agents)**
- Cloudflare launched "signed agents" on 2025-08-28 as "an extension of our verified bots program": agents "generally directed by an end user instead of a single company", whose infrastructure signs HTTP requests with Web Bot Auth. First cohort: **ChatGPT agent (OpenAI), Goose (Block), Browserbase, Anchor Browser**; Cloudflare Browser Rendering is also signed. Cloudflare calls message signatures "only step one." — [Cloudflare blog, "The age of agents: cryptographically recognizing agent traffic"](https://blog.cloudflare.com/signed-agents/)
- Web Bot Auth mechanics (Cloudflare docs): operator hosts a key directory at `/.well-known/http-message-signatures-directory` serving a JWKS of public keys; requests carry RFC 9421 `Signature-Input`/`Signature` headers with `tag="web-bot-auth"`, plus a `Signature-Agent` header (structured string, e.g., a URL pointing to the directory). Cloudflare supports only a subset of RFC 9421 components; unsupported components or non-ASCII values make verification fail. — [Cloudflare developer docs: Web Bot Auth](https://developers.cloudflare.com/bots/reference/bot-verification/web-bot-auth); background posts [Cloudflare: Web Bot Auth](https://blog.cloudflare.com/web-bot-auth), [Cloudflare: verified bots with cryptography](https://blog.cloudflare.com/verified-bots-with-cryptography)
- IETF: the individual draft `draft-meunier-web-bot-auth-architecture` (v03, Aug 2025) has progressed to a working-group document, **`draft-ietf-webbotauth-httpsig-protocol-00` ("HTTP Message Signatures for Bots", Sept 2026, Standards Track)**, co-authored by T. Meunier (Cloudflare) and S. Major (Google); it requires signed requests to carry a `Signature-Agent` header. Still a draft; details can change. — [IETF datatracker: draft-ietf-webbotauth-httpsig-protocol](https://datatracker.ietf.org/doc/html/draft-ietf-webbotauth-httpsig-protocol); [draft-meunier-web-bot-auth-architecture-03](https://datatracker.ietf.org/doc/html/draft-meunier-web-bot-auth-architecture-03)
- OpenAI Operator: the Cloudflare signed-agents post names ChatGPT agent but **does not mention Operator** by name (Operator was folded into ChatGPT agent in 2025 **[UNVERIFIED]**). Specific OpenAI header values (e.g., `Signature-Agent: "https://chatgpt.com"`) were not confirmed this session **[UNVERIFIED]**. — [Cloudflare blog](https://blog.cloudflare.com/signed-agents/)

**Agentic commerce identity**
- **Visa Trusted Agent Protocol (TAP)**, Oct 2025, developed with Cloudflare: each approved agent gets a signing key used as a cryptographic credential; lets merchants "understand the identity and origin of an agent, confirming it is valid and operating with a specific shopping mission." Open spec and reference code on GitHub. — [Visa press release](https://corporate.visa.com/en/sites/visa-perspectives/press-releases/visa-unveils-trusted-agent-protocol-for-ai-commerce.html); [Visa developer TAP specs](https://developer.visa.com/capabilities/trusted-agent-protocol/trusted-agent-protocol-specifications); [github.com/visa/trusted-agent-protocol](https://github.com/visa/trusted-agent-protocol)
- **Google Agent Payments Protocol (AP2)**, announced 2025-09-16: trust via **Mandates**, "tamper-proof, cryptographically-signed digital contracts" proving user instructions, signed with Verifiable Credentials; three types (Intent, Cart, Payment Mandates); payment-agnostic but v1 targets card rails; builds on A2A and MCP. — [Google Cloud blog: announcing AP2](https://cloud.google.com/blog/products/ai-machine-learning/announcing-agents-to-payments-ap2-protocol/?hl=en); [ap2-protocol.org](https://ap2-protocol.org/index.md)
- FIDO Alliance CTO states Google AP2 and Mastercard's Verifiable Intent (co-developed with Google) were contributed to the FIDO Alliance (date not confirmed). — [FIDO Alliance blog](https://www.fidoalliance.org/building-the-trust-layer-for-agentic-payments-with-ap2-and-verifiable-intent/)
- A vendor analysis (Didit, an identity vendor with commercial interest) frames TAP as agent recognition + signed intent at the merchant edge, AP2 as authorization artefacts binding user intent to checkout, and notes identity proofing of new customers sits outside both. — [Didit blog](https://updates.didit.me/blog/agentic-commerce-identity-layer/)
- World (Worldcoin) **AgentKit** (beta, March 2026) lets verified World ID holders register agents so an agent can prove a unique human stands behind it without revealing identity; integrates with x402 (Coinbase/Cloudflare payment protocol); one human can delegate to unlimited agents. — [The Register, 2026-03-17](https://www.theregister.com/2026/03/17/worldcoin_identity_ai_agents_whatever/); [Semafor, 2026-10-23](https://www.semafor.com/article/10/23/2026/ai-startup-world-launches-proof-of-human-tools-aimed-at-agentic-commerce)

**Behavioural and fingerprint detection (unsigned agents)**
- **FP-Agent** (UC Davis, arXiv 2605.01247, May 2026): 7 agents (OpenAI Atlas, ChatGPT Agent, Claude for Chrome, Perplexity Comet, Manus, Browser Use, Skyvern), 1,000 trials each vs 546 human sessions on a honey site; 418 browser-fingerprint + 50 behavioural features, XGBoost. Behavioural and combined classifiers reach **F1 ~0.999-1.000**; browser fingerprints alone ~0.8. Signals: agents "teleport" the mouse (events only at click location, no mousemove stream); ChatGPT Agent/Atlas/Comet paste text; keystroke agents type with ~1-10 ms inter-key latency vs much higher, more variable human latency; agents scroll in discrete jumps (instant DOM scroll for Skyvern/Manus; short bursts for vision-based agents). Combined classifier plateaus after ~1 min of observation. Cloudflare free bot management fully blocked only **1 of 7** agents (Manus); several agents (Atlas, Browser Use, Comet, Skyvern) do not self-identify. — [arXiv 2605.01247](https://arxiv.org/abs/2605.01247)
- Other 2026 papers on agent detection (abstract-level only, not read in full): "Known By Their Actions: Fingerprinting LLM Browser Agents via UI Traces" (Oxford, identifies the *underlying model* of a browser agent passively) [arXiv 2605.14786](https://arxiv.org/abs/2605.14786); "Whose Agent Are You? Multi-Layer Fingerprinting and Attribution of Autonomous Web Agents" [arXiv 2606.20910](https://arxiv.org/abs/2606.20910); "On the Internet, Nobody Knows You're an LLM Bot: Unmasking Web Agents with Multi-Layer Fingerprinting" [arXiv 2606.30119](https://arxiv.org/abs/2606.30119); "What Does It Take to Detect an AI Agent? Minimal Feature Sets for Behavioral Detection" (argues agents are a third traffic class, neither human nor classic bot) [arXiv 2607.26935](https://arxiv.org/abs/2607.26935); "Broken Gates: Re-evaluating Web Bot Defenses in the Age of LLM Agents" [arXiv 2607.18659](https://arxiv.org/abs/2607.18659); "AgentShield: Fortifying Web Applications Against AI Agents and Agentic Browsers" (UIC/Amazon) [arXiv 2610.41181](https://arxiv.org/abs/2610.41181); "Proof-of-Agentness: Towards Verifying Agents on the Web" [arXiv 2610.35288](https://arxiv.org/abs/2610.35288); "Are Web Agents Still Detectable? Stress-Testing Bot Defenses with Coordinated Evasion" (Nov 2026) [arXiv 2611.31962](https://arxiv.org/abs/2611.31962)
- "Say Shibboleth: Fingerprinting the LLMs and Harnesses Behind Agentic Attacks" (Nov 2026) infers attacker LLM version and harness from telemetry of agentic cyberattacks. — [arXiv 2611.12386](https://arxiv.org/abs/2611.12386) (abstract only)
- "Who Is Behind the Harness? Verifying Model Identity in Coding Agents through Behavioral Fingerprinting" (Tsinghua, Sept 2026). — [arXiv 2609.28559](https://arxiv.org/abs/2609.28559) (abstract only)

**CAPTCHAs vs multimodal agents**
- Personhood-credentials paper (2024) already states "CAPTCHAs are inadequate against sophisticated AI." — [arXiv 2408.07892](https://arxiv.org/abs/2408.07892)
- 2025-2026 literature treats visual CAPTCHAs as solvable by MLLM agents and proposes new designs: COGNITION (Missouri S&T/USF/**Visa**) evaluates MLLM CAPTCHA solvers and defences [arXiv 2512.02318](https://arxiv.org/abs/2512.02318); CAPTCHA solving for native GUI agents via self-corrective training (UIUC) [arXiv 2603.23559](https://arxiv.org/abs/2603.23559); CaptchaMind RL solvers (Alibaba) [arXiv 2605.19538](https://arxiv.org/abs/2605.19538); "CAPTCHAs in the Agentic Era: Solvers That Learn from Every Encounter" [arXiv 2609.02393](https://arxiv.org/abs/2609.02393); CaptchaAgent [arXiv 2610.12866](https://arxiv.org/abs/2610.12866); defensive "Motion Vision CAPTCHA" exploiting temporal-only information against GUI agents [arXiv 2609.27461](https://arxiv.org/abs/2609.27461); "Perceptual Gaps: ASCII Art and Overlapping Audio as CAPTCHA" states "traditional CAPTCHAs have become obsolete" [arXiv 2604.03612](https://arxiv.org/abs/2604.03612); "HLL: Can Agents Cross Humanity's Last Line of Verification?" [arXiv 2606.02449](https://arxiv.org/abs/2606.02449). Specific solve-rate numbers from these papers were not extracted this session.

### Inferences
- A practical agent detector should be tiered: (1) verify Web Bot Auth / TAP signatures and AP2 mandates (cheap, high-precision positive ID of cooperative agents); (2) for unsigned traffic, score browser fingerprint (headless/cloud environment tells like UTC timezone, no fonts, fixed resolutions) plus behavioural telemetry (mousemove continuity, keystroke timing distributions, paste/change-event use, scroll granularity); (3) classify into human / signed agent / unsigned agent / classic bot rather than binary.
- Behavioural separability is an artefact of current agent harnesses, not a law; FP-Agent's own authors expect an arms race, and the Nov 2026 "coordinated evasion" paper suggests it has started. Durable signals will increasingly be cryptographic (who vouches) rather than behavioural (how it moves).
- CAPTCHAs should be treated as a rate-limiting/cost signal, not a human proof.

### Gaps
- No public quantitative data found on the share of web traffic that is signed vs unsigned agents.
- Exact OpenAI ChatGPT agent signing headers and whether Anthropic/Google/Perplexity agents now sign were not verified.
- Quantitative CAPTCHA solve rates of frontier agents (e.g., reCAPTCHA v2/v3, Turnstile, hCaptcha) not extracted.

## 2. Conversational and voice AI detection

### Takeaway
LLMs now pass controlled three-party Turing tests when given a humanlike persona (GPT-4.5 judged human 73% of the time), so "talk to it and judge" is no longer a reliable detector; voice channels see fast-growing synthetic-voice fraud, with detection shifting to acoustic/channel analytics (Pindrop) and liveness.

### Cited Findings
- Jones & Bergen (UC San Diego), "Large Language Models Pass the Turing Test" (arXiv 2503.23674, 31 Mar 2025): randomized three-party test; **GPT-4.5 with a humanlike persona prompt was judged human 73% of the time**, significantly more often than the real human; LLaMa-3.1-405B with persona 56%; baselines ELIZA ~23% and GPT-4o ~21%; GPT-4.5 without persona ~36%. Not peer reviewed at time of reporting. — [arXiv 2503.23674](https://arxiv.org/abs/2503.23674v1); [UCSD news](https://today.ucsd.edu/story/ai-can-seem-more-human-than-real-humans-in-a-classic-turing-test-study-finds)
- Pindrop 2025 Voice Intelligence & Security Report (June 2025; based on >1.2B calls 2023-2024): synthetic voice attacks +475% at insurers and +149% at banks in 2024; projected deepfake calls +155% in 2025; projected contact-center fraud exposure $44.5B in 2025; flags real-time meeting platforms (Zoom/Teams) as next frontier; companion material on agentic AI that can "sound human, act autonomously and scale impersonation fraud." The widely quoted "+1,300%" figure is a headline number and may not be like-for-like. — [Pindrop report PDF](https://www.pindrop.com/wp-content/uploads/2025/07/Voice-Intelligence-and-Security-Report-Report-June-2025.pdf); [Infosecurity Magazine](https://www.infosecurity-magazine.com/news/ai-voice-virtual-meeting-fraud/)
- Zoom plans to integrate World ID to verify call participants against deepfake impersonation; DocuSign testing World ID for signatures. — [Axios, 2026-04-17](https://axios.com/2026/04/17/worldcoin-zoom-shopify-retail-partnership)

### Inferences
- The Turing-test result implies interrogation strategies yield weak signal in short chats against persona-prompted models; durable conversational signals are likely (a) latency/timing distributions, (b) model-idiosyncrasy classifiers on accumulated text (see Section 4), and (c) out-of-band verification (callbacks, credentials).
- In the Jones & Bergen study the persona prompt was the decisive factor (36% vs 73%), so detection systems should assume adversaries prompt for humanlike personas.

### Gaps
- Interrogation-strategy effectiveness data (which questions most reveal AI) were not extracted from the Jones & Bergen paper this session; earlier work by the same authors reported interrogators relied on style/socio-emotional cues more than knowledge **[UNVERIFIED]**.
- No independent accuracy benchmarks for Pindrop's detector found; vendor figures are self-reported.
- Pindrop's later report "Inside the 2025 AI Fraud Spike" (Jan-Dec 2025 data) not verified.

## 3. Proof of personhood and its limits

### Takeaway
Personhood credentials (PHCs) shift the question from "is this text/behaviour AI?" to "has a verified unique human vouched for this account or agent?" World ID is the most deployed system and in 2026 extended to delegated agents; critics argue the real need is accountable delegation, and that PHCs do not stop humans renting or delegating credentials to bots.

### Cited Findings
- Adler, Hitzig, Jain et al. (~30 authors incl. OpenAI, Microsoft, academia), "Personhood credentials: Artificial intelligence and the value of privacy-preserving tools to distinguish who is real online" (arXiv 2408.07892, Aug 2024, v4 Jan 2025): credentials prove one is a real human without revealing identity; stored on device, verified with zero-knowledge proofs; issuance combines offline checks with cryptography; argues CAPTCHAs are inadequate and strict ID verification insufficiently private; recommends piloting PHCs, e.g., built atop digital driver's licences. — [arXiv 2408.07892](https://arxiv.org/abs/2408.07892)
- World ID (April 2026) upgraded and open-sourced its protocol with three assurance tiers: selfie, government ID, in-person Orb iris scan; relying parties choose the tier. Partners announced: Zoom, DocuSign; retail/Shopify push. — [Axios, 2026-04-17](https://axios.com/2026/04/17/worldcoin-zoom-shopify-retail-partnership)
- AgentKit (March 2026): delegation of World ID to agents, unlimited agents per human. — [The Register](https://www.theregister.com/2026/03/17/worldcoin_identity_ai_agents_whatever/)
- Critique: a panel summary argues agents need "accountable delegation" more than "proof of human." — [Dock.io](https://www.dock.io/post/inside-world-id-how-proof-of-human-works-video-and-takeaways)

### Inferences
- Unlimited delegation (one human, many agents) means a PHC proves "a human is accountable," not "a human is present"; detectors should combine PHC signals with per-credential rate limits and behavioural anomaly scores (one credential driving many concurrent sessions).
- PHC tiers allow risk-based policy: selfie-tier credentials inherit the deepfake/injection risk discussed in Section 7.

### Gaps
- No independent security evaluation of World ID's 2026 protocol or of credential-rental markets found this session.
- Number of Orb-verified users in 2026 not verified.

## 4. Model attribution: which model produced this content?

### Takeaway
Text from different LLMs carries strong, persistent idiosyncrasies: a fine-tuned embedding classifier reaches 97.1% accuracy across five frontier chat APIs, and the signal survives paraphrasing and translation (~91%). 2026 work extends this to robust attribution, multi-resolution fingerprints, reasoning-graph attribution and agent-model identification. Image attribution has moved to open-set, few-shot, training-free and lineage-aware attribution.

### Cited Findings
**Text**
- Sun, Yin, Xu, Kolter, Liu, "Idiosyncrasies in Large Language Models" (arXiv 2502.12150, Feb 2025): LLM2vec + linear head, LoRA fine-tuned, 10k samples/model, 512-token inputs. **5-way (ChatGPT/GPT-4o, Claude-3.5-Sonnet, Grok-2, Gemini-1.5-Pro, DeepSeek-V3): 97.1%** (chance 20%). Binary pairs >90%, many ~99%; within Qwen2.5 family (7B-72B) 4-way 59.8%; base vs instruct 96.8%. OOD across prompt datasets: 98.9% (UltraChat->Cosmopedia). Length/format constraints only reduce accuracy slightly (96.3%->93.0%). ~50% accuracy from the **first token alone** for chat/instruct models; saturates beyond ~256 tokens. Markdown-only skeleton still gives 73.1% (chat APIs). Paraphrased 91.4%, translated to Chinese 91.8%, summarized 58.1%. Word shuffling barely hurts; letter shuffling drops to chance. Only 10 training samples still give 40.3%. Fine-tuning on another model's outputs propagates its idiosyncrasies (98.9% distinguishable). — [arXiv 2502.12150](https://arxiv.org/abs/2502.12150)
- 2026 follow-ups (abstract-level): "Who's Behind the Text? Robust Model Authorship Attribution" (KAIST, Oct 2026) [arXiv 2610.19583](https://arxiv.org/abs/2610.19583); "Every Model Leaves a Trace: Multi-Resolution LLM Fingerprinting" (Oct 2026, how finely related models can be distinguished) [arXiv 2610.28434](https://arxiv.org/abs/2610.28434); "Show Me How You Reason and I'll Tell You Who You Are: Reasoning Graphs for Robust LLM Authorship Attribution" [arXiv 2607.14905](https://arxiv.org/abs/2607.14905); "Known By Their Actions" identifies the model behind a browser agent from UI traces [arXiv 2605.14786](https://arxiv.org/abs/2605.14786)

**Images**
- 2025-2026 attribution work (abstract-level): open-set and progressive discovery of face generators (Face-Trace) [arXiv 2607.07545](https://arxiv.org/abs/2607.07545); unknown-aware AIGC attribution [arXiv 2601.00218](https://arxiv.org/abs/2601.00218); few-shot attribution of unseen generators [arXiv 2509.25682](https://arxiv.org/abs/2509.25682); incremental attribution as new generators appear (IncreFA) [arXiv 2604.17736](https://arxiv.org/abs/2604.17736); training-free reference-based attribution [arXiv 2607.12052](https://arxiv.org/abs/2607.12052); scalable black-box Raw-Patch Attribution (Tel Aviv) [arXiv 2608.15652](https://arxiv.org/abs/2608.15652); diffusion attribution via spectral coupling of denoiser responses [arXiv 2606.28092](https://arxiv.org/abs/2606.28092); intra-architecture Stable Diffusion attribution benchmark [arXiv 2611.06000](https://arxiv.org/abs/2611.06000); **open-world lineage attribution** ("Fingerprints Run in the Family", BU/USC/Toronto/Google, Nov 2026: most generators are fine-tunes of few base models) [arXiv 2611.36977](https://arxiv.org/abs/2611.36977); proactive secret-pixel attribution (SPRINT) [arXiv 2508.05691](https://arxiv.org/abs/2508.05691); causal fingerprints [arXiv 2509.15406](https://arxiv.org/abs/2509.15406); DeepfakeGenome facial deepfake attribution (Tencent) [arXiv 2611.06046](https://arxiv.org/abs/2611.06046); attributing unified multimodal model images [arXiv 2605.25254](https://arxiv.org/abs/2605.25254)

### Inferences
- Model attribution is easier than human-vs-AI detection: models differ from each other in stable, semantic-level ways that survive paraphrase. A practical build: LLM2vec/modern embedding + linear head trained on a continually refreshed corpus of outputs from current models, with an "unknown/other" open-set class.
- Within-family and distilled models are the hard cases (59.8% within Qwen2.5), and idiosyncrasy inheritance via distillation means attribution yields "model lineage" rather than "exact model."
- Lineage-aware attribution (images) and propagation of idiosyncrasies (text) point to a shared "family tree" output for the detector.

### Gaps
- No standardized 2026 benchmark numbers across GPT-5-era / Claude 4-era / Gemini 3-era models were extracted; the 97.1% figure is on late-2024 models.
- Robustness of attribution to adversarial style-transfer by another LLM not quantified beyond paraphrase/translation.

## 5. Model fingerprinting, provenance and distillation detection

### Takeaway
Three families: (1) **intrinsic/weight fingerprints** (white-box, e.g., spectral, attention, computational-trajectory signatures), (2) **injected/behavioural fingerprints** (backdoor-style instructional fingerprints, watermark-distillation fingerprints verified through black-box APIs), and (3) **distillation detection** (radioactive watermarks). October 2026 breakthroughs: near-tie watermark teachers that exploit multi-query aggregation (arXiv 2610.04169), and Meta FAIR's **WM-Basin**, which detects distilled students from black-box outputs at 79% TPR / 0.1% FPR vs 29% for prior SOTA (arXiv 2610.37266).

### Cited Findings
- **arXiv 2610.04169** (Hwang, Nasery, Oh, Ok; POSTECH/UW; 3 Oct 2026), "Language Model Fingerprinting Requires Rethinking Watermark Teachers": watermark-distillation fingerprinting distils a KGW-style text watermark into weights on a designated domain (e.g., French) so the model owner can identify the model behind a black-box API; advantages: statistical detection with false-positive control, natural-looking outputs, robustness to decoding changes, quantization, pruning and fine-tuning. Finds prior protocol (Gloaguen et al., 2026) understates quality loss and favours overly strong teachers (KGW δ=4). Key insight: unlike text watermarking, **fingerprint verification aggregates signal across queries, so sparser signals suffice**; proposes **near-tie restriction** (bias only tokens whose logits are close to the base model's top-1), improving detection-quality frontiers across models and when combined with existing watermark schemes. — [arXiv 2610.04169](https://arxiv.org/abs/2610.04169)
- **arXiv 2610.37266** (Chang, Elsahar, Sander, Fernandez et al.; FAIR, Meta Superintelligence Labs; 27 Oct 2026), "Watermark Basins: Black-Box Detection of Distilled LLMs": training on watermarked teacher traces embeds a key-specific geometric signal in parameter space orthogonal to the ordinary task fine-tuning subspace ("watermark basin"). **WM-Basin** maps suspect API outputs to gradients via a fixed clean probe model, projects out task directions, and ranks the claimed key's alignment against M decoy keys to get a p-value. Students 135M-8.2B distilled on math reasoning: at 0.1% FPR, **79% TPR (n-gram=1) and 45% (n-gram=3) vs 29% and 1.3% for the token-level baseline (Sander et al., 2024)**; at p≤0.05 detects 96-100% for every teacher; survives quantization, pruning and RL post-training; near chance when ≤10% of traces watermarked, >90% TPR when ≥75%. Paper cites API distillation as a major 2026 threat (Anthropic 2026; Google Threat Intelligence Group 2026). — [arXiv 2610.37266](https://arxiv.org/abs/2610.37266)
- "Retrospective Distillation Attribution via Normalized Response Similarity" (POSTECH, Sept 2026): attribute distillation without prior watermarking. — [arXiv 2609.32749](https://arxiv.org/abs/2609.32749) (abstract only)
- Behavioural/black-box fingerprints 2025-2026 (abstract-level): Fingerprinting LLMs via Prompt Injection (Duke/Ant) [arXiv 2509.25448](https://arxiv.org/abs/2509.25448); FLIPS instance-fingerprinting (prompt + sampling config) [arXiv 2606.03330](https://arxiv.org/abs/2606.03330); SetPrint setwise response-change fingerprints [arXiv 2611.12950](https://arxiv.org/abs/2611.12950); DistDNA fingerprinting under stochastic decoding (NUS) [arXiv 2611.27831](https://arxiv.org/abs/2611.27831); targeted counterfactual fingerprinting (HUST/Alibaba/Microsoft) [arXiv 2608.08195](https://arxiv.org/abs/2608.08195); AdaptPrint [arXiv 2608.22213](https://arxiv.org/abs/2608.22213); fingerprinting multimodal LLMs [arXiv 2609.20457](https://arxiv.org/abs/2609.20457)
- Weight/intrinsic fingerprints (abstract-level): AttnDiff attention-based differential fingerprinting [arXiv 2604.05502](https://arxiv.org/abs/2604.05502); training-free spectral weight fingerprints [arXiv 2610.30626](https://arxiv.org/abs/2610.30626); computational-trajectory intrinsic fingerprints [arXiv 2610.34675](https://arxiv.org/abs/2610.34675)
- Survey: "SoK: Large Language Model Copyright Auditing via Fingerprinting" (Aug 2025). — [arXiv 2508.19843](https://arxiv.org/abs/2508.19843)
- Attack surface: "Your 'Pro' LLM Subscription May Actually Be 'Free': Exposing Fingerprint Spoofing Risks in LLM Inference Services" (Penn State, June 2026) shows black-box fingerprints used to verify that APIs serve the advertised model can be spoofed. — [arXiv 2606.16100](https://arxiv.org/abs/2606.16100) (abstract only)
- Instructional Fingerprinting (Xu et al., 2024, arXiv 2401.12255) — backdoor-style (key, response) pairs implanted by instruction tuning; and HuRef (arXiv 2312.04828), weight-invariant human-readable fingerprints — both cited as foundational in 2610.04169's related work ("backdoor-based (Xu et al., 2024a; Russinovich & Salem, 2024; Nasery et al., 2025b)") — [arXiv 2610.04169](https://arxiv.org/abs/2610.04169); specific arXiv IDs/details of these two **[UNVERIFIED this session]**.

### Inferences
- The unifying breakthrough is **aggregation over many queries/samples**: both 2610.04169 and 2610.37266 accept per-response weak signals and win by accumulating evidence across responses with p-value control. This is the same principle as account-level detection (Section 8).
- For an AGI-era detector, distillation detection now requires the *teacher* to watermark proactively; retrospective methods (2609.32749, idiosyncrasy inheritance from 2502.12150) give weaker, non-cryptographic evidence.
- Fingerprint spoofing (2606.16100) means black-box "is this the advertised model?" checks need challenge freshness/secret probes.

### Gaps
- Performance of WM-Basin outside math reasoning or against deliberate watermark-scrubbing (paraphrasing traces before distillation) not extracted.
- No production deployments of LLM fingerprinting by major providers publicly confirmed.

## 6. Coordinated inauthentic behaviour (CIB) with LLMs

### Takeaway
Platform threat reports (OpenAI, Meta) show AI is used across influence ops and scams but mostly as a productivity tool combined with traditional infrastructure; detection relies heavily on account/network signals and provider-side telemetry rather than content-only classifiers. The fox8 botnet study showed content-level detectors failed while a careless artefact ("as an AI language model") plus network analysis exposed 1,140 accounts.

### Cited Findings
- **fox8** (Yang & Menczer, Indiana University, arXiv 2307.16336, 2023): ≥1,140 X/Twitter accounts found by searching "as an AI language model" (Oct 2022-Apr 2023), validated by manual annotation; promoted crypto/blockchain/NFT content; **OpenAI's detector and GPTZero classified the bot tweets as human**; authors warn "fox8 is likely the tip of the iceberg: the operators of other LLM-powered bots may not be as careless." — [arXiv 2307.16336](https://arxiv.org/abs/2307.16336); [Tech Policy Press](https://techpolicy.press/researchers-identify-false-twitter-personas-likely-powered-by-chatgpt)
- OpenAI threat reports: series since ~2024 with editions Feb 2025, June 2025, Oct 2025 and **Feb 2026 ("Disrupting malicious uses of our models: an update, February 2026", published 2026-02-25)**; Feb 2026 case studies include romance scams and scam networks "Date Bait" and "False Witness"; one scam network combined manual ChatGPT prompting with an automated chatbot; OpenAI notes actors combine AI with traditional tools (websites, social accounts) and may use different AI models at different workflow stages. — [OpenAI: disrupting malicious AI uses](https://openai.com/index/disrupting-malicious-ai-uses); [Feb 2026 PDF](https://cdn.openai.com/pdf/df438d70-e3fe-4a6c-a403-ff632def8f79/disrupting-malicious-uses-of-ai.pdf)
- Meta: Q1 2025 Adversarial Threat Report disrupted three covert influence ops (China, Iran, Romania); China-linked network used AI-generated profile images; Meta publishes threat indicators. Q2-Q3 2025 report (Dec 2025) adds CIB research, updated attribution of Iran-linked "Endless Mayfly", and AI-security insights. In 2024 Meta said "We're not seeing generative AI being used in terribly sophisticated ways." Details from secondary summaries. — [Meta threat reporting index](https://transparency.meta.com/en-us/metasecurity/threat-reporting/); [Anvilogic summary](https://www.anvilogic.com/threat-reports/meta-influence-campaigns)
- Academic LLM-era social bot detection (abstract-level): "Social bot detection in the age of ChatGPT: Challenges and opportunities" (USC, Oct 2026) [arXiv 2610.02386](https://arxiv.org/abs/2610.02386); "Breaking and Defending LLM-Powered Social Media Bot Detection Systems" [arXiv 2608.15893](https://arxiv.org/abs/2608.15893); TRACE-Bot (semantic + AIGC behavioural patterns) [arXiv 2604.02147](https://arxiv.org/abs/2604.02147); MAG-Bot multi-agent dossier auditing on TwiBot-22 graphs [arXiv 2608.16908](https://arxiv.org/abs/2608.16908); adversarial creation/detection of AI social-bot content [arXiv 2606.07219](https://arxiv.org/abs/2606.07219)

### Inferences
- Content-level AI-text detection alone is insufficient for CIB (fox8); robust pipelines combine (a) leaked-artefact search (refusal strings, persona-prompt leakage), (b) model-idiosyncrasy attribution aggregated per account/cluster, (c) graph features (co-retweet, co-URL, synchronized posting) and temporal features (posting cadence, burst synchrony), and (d) provider-side telemetry sharing (OpenAI/Meta indicators).
- Because operators may switch models across workflow stages (OpenAI), attribution should be per-cluster distributions over models, not single labels.

### Gaps
- Specific graph/temporal method benchmarks for LLM botnets (e.g., coordination-network precision/recall) were not extracted this session.
- OpenAI June/Oct 2025 report contents (e.g., number of operations) and any Microsoft/Google 2026 reports not verified.
- No primary Meta 2026 report text fetched.

## 7. AI-generated papers/peer reviews and synthetic identities (KYC)

### Takeaway
Roughly a fifth of ICLR 2026 reviews were flagged as fully AI-generated by a commercial detector, corroborated by an independent ~20% estimate, but false positives on human-polished text are a live concern. KYC faces fast-growing camera-injection deepfake attacks; vendor data show triple-digit growth.

### Cited Findings
- Pangram Labs analysed ICLR 2026: 19,490 papers and 75,800 reviews; **21% (15,899) of reviews flagged fully AI-generated**, over half with some AI involvement; AI reviews longer and averaged slightly higher scores (4.4 vs 4.1). — [Pangram blog](https://pangram.com/blog/pangram-predicts-21-of-iclr-reviews-are-ai-generated)
- Independent UPenn study (arXiv 2602.00319) estimates ~20% of ICLR and ~12% of Nature Communications 2025 reviews AI-generated. — [arXiv 2602.00319](https://arxiv.org/html/2602.00319)
- Counterpoint (arXiv 2603.20450): all detectors misclassify a non-trivial fraction of LLM-polished reviews as AI-generated, risking false accusations; the 21% figure was reported "with little scrutiny." — [arXiv 2603.20450](https://arxiv.org/html/2603.20450v1)
- iProov 2026 Threat Intelligence Report: **injection attacks against iOS +741% over 2025** (H2 2025 +1,151% vs H2 2024); Southeast Asia +720% in Q3 2025. — [finanznachrichten (iProov release)](https://finanznachrichten.de/nachrichten-2026-04/68145315-iproov-issues-annual-threat-intelligence-report-004.htm)
- Group-IB/iProov: deepfake-as-a-service; one financial institution logged 8,065 injection attempts on KYC liveness Jan-Aug 2025. — [Biometric Update](https://www.biometricupdate.com/202601/deepfake-as-a-service-revolutionizing-biometrics-spoofing-and-identity-fraud-report)
- Signicat (Feb 2025): deepfakes rose from 0.1% to ~6.5% of detected fraud attempts over three years (+2,137%). — [BetaNews](https://betanews.com/article/deepfake-fraud-attempts-grow-over-2000-percent)
- Entrust 2025 Identity Fraud Report: digital forgeries 57.46% of document fraud, +244% YoY. — [Entrust](https://www.entrust.com/blog/2024/11/rise-of-sophisticated-fraud-and-deepfakes-at-scale)
- WEF 2026: typical attack chain = forged/stolen documents -> face-swapped media -> camera injection into live checks. — [WEF report PDF](https://reports.weforum.org/docs/WEF_Unmasking_Cybercrime_Strengthening_Digital_Identity_Verification_against_Deepfakes_2026.pdf)

### Inferences
- For KYC, the decisive defence is injection detection (virtual camera / emulator / hooked API detection, device attestation) rather than pixel-level deepfake detection alone.
- For reviews/papers, detectors should output calibrated likelihoods with explicit "AI-polished" vs "AI-generated" classes to avoid misconduct false positives.

### Gaps
- No Onfido 2025/2026 report found; a "783% injection attack" figure appears only in an untraceable blog post (not used).
- AI-generated full papers (vs reviews) prevalence numbers not extracted.

## 8. Breakthrough ideas: multi-sample/account-level detection, cryptographic agent identity, "know your agent"

### Takeaway
The strongest AGI-era detection gains come from moving the unit of analysis from a single sample to many samples (account, session, model, cluster) with statistical aggregation, and from moving from "detect" to "verify" via cryptographic agent identity chains (operator key -> agent -> user mandate -> human credential).

### Cited Findings
- Multi-query aggregation as an explicit design principle: fingerprint verification "can aggregate signal across queries, making sparser watermark signals viable." — [arXiv 2610.04169](https://arxiv.org/abs/2610.04169)
- Rank-test aggregation over many suspect outputs gives 79% TPR at 0.1% FPR where token-level per-sample stats give 29%. — [arXiv 2610.37266](https://arxiv.org/abs/2610.37266)
- Sample-efficiency evidence for attribution: ~50% model-identification from the first token; accuracy rises with tokens to ~256; 10 labelled samples give 40.3% 5-way. — [arXiv 2502.12150](https://arxiv.org/abs/2502.12150)
- Session-level behavioural detection plateaus after ~1 minute (combined features) / ~3 minutes (behaviour only). — [arXiv 2605.01247](https://arxiv.org/abs/2605.01247)
- Theoretical basis: Chakraborty et al. 2023 "On the Possibilities of AI-Generated Text Detection" (arXiv 2304.04736) argue detection becomes possible with enough samples even when distributions are close, via sample-complexity bounds **[UNVERIFIED this session]**.
- Cryptographic agent identity stack: Web Bot Auth (operator signs requests) — [IETF draft](https://datatracker.ietf.org/doc/html/draft-ietf-webbotauth-httpsig-protocol); Visa TAP (approved-agent keys + shopping intent) — [Visa](https://developer.visa.com/capabilities/trusted-agent-protocol/trusted-agent-protocol-specifications); AP2 mandates as VCs (user authorization) — [Google Cloud](https://cloud.google.com/blog/products/ai-machine-learning/announcing-agents-to-payments-ap2-protocol/?hl=en); World AgentKit (human behind agent) — [The Register](https://www.theregister.com/2026/03/17/worldcoin_identity_ai_agents_whatever/); personhood credentials with ZK proofs — [arXiv 2408.07892](https://arxiv.org/abs/2408.07892)
- "Proof-of-Agentness" reframes verification for the agent era (verifying agents, not just excluding bots). — [arXiv 2610.35288](https://arxiv.org/abs/2610.35288) (abstract only)

### Inferences
- **Know Your Agent (KYA) framework** a developer can build (synthesised from the above, not a single published standard): (1) *Transport identity* — verify Web Bot Auth signature and key directory; (2) *Operator identity* — signed-agent/verified-bot registry membership, TAP key; (3) *Delegation/intent* — AP2 mandate or equivalent VC scoped to the task; (4) *Human accountability* — PHC/World ID tier, with per-credential agent quotas; (5) *Model identity* — optional attribution/fingerprint of the model behind the agent (2605.14786, 2609.28559); (6) *Behavioural consistency* — FP-Agent-style telemetry to detect unsigned or spoofed agents and credential sharing; (7) *Account/cluster aggregation* — sequential hypothesis tests accumulating evidence across sessions with FPR control.
- The term "know your agent" is used informally across vendors; no single authoritative KYA standard was found this session.

### Gaps
- No published end-to-end evaluation of a layered KYA stack found.
- No quantitative study found of account-level (vs per-post) LLM-text detection on real social platforms in 2025-2026.
