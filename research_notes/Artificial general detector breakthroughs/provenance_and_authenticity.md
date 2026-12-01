# Cryptographic Provenance and "Verify the Real" Infrastructure (state as of 2026-12-01)

> Method note: these notes come from 16 web searches and fetches run on 2026-12-01. Items tagged **[background, not re-verified]** come from the researcher's prior knowledge (cutoff mid-2026) and were not confirmed in this session. Treat them as leads to check, not as citable facts. Several search results came from low-quality SEO or vendor blogs; they are flagged where used. Some arXiv IDs (26xx.xxxxx) and dates in the results could not be independently cross-checked.

## 1. C2PA / Content Credentials: spec version, 2025–2026 changes, adoption, and weaknesses

### Takeaway
C2PA is now at spec 2.3 (Jan 2026), and some sources cite a 2.4 (Apr 2026). The direction of change is "durable" credentials: hard-bound signed manifests plus soft bindings (watermarks and fingerprints) that can be resolved against manifest repositories through a standard Soft Binding Resolution API. Adoption at capture is real but patchy. Google Pixel 10 (Assurance Level 2) is the reference point. Samsung covers AI edits only. Apple has no C2PA support. Platforms still mostly strip manifests. The Nikon Z6III incident (Sept 2025) and a 2026 formal-methods critique show that trust in the signer and the device, plus revocation checking, are the weak links, not the cryptography.

### Cited Findings
**Spec versions and changes**
- The C2PA Technical Specification 2.3 PDF is dated 2026-01-05. The companion Explainer 2.2 release is dated 2025-12-11. — [C2PA 2.3 spec PDF](https://spec.c2pa.org/specifications/specifications/2.3/specs/_attachments/C2PA_Specification.pdf); [Explainer](https://spec.c2pa.org/specifications/specifications/2.3/explainer/_attachments/Explainer.pdf)
- 2.3 revision notes add supplementary specifications for a **Soft Binding Resolution API**, new ingredient-assertion fields for recovering a manifest through a soft binding, and improved soft-binding assertions. 2.3 also says manifests "shall not be written using deprecated soft bindings." — [C2PA 2.3 spec (HTML)](https://spec.c2pa.org/specifications/specifications/2.3/specs/C2PA_Specification.html)
- A secondary source says 2.3 added fine-grained actions for recording watermarking (unverified secondary). — [metaprompt.ai explainer](https://metaprompt.ai/posts/how-synthid-c2pa-work)
- The 2.2 spec already defines a **Durable Content Credential** as a credential with one or more soft bindings that let it be discovered in a manifest repository. — [C2PA 2.2 spec PDF](https://spec.c2pa.org/specifications/specifications/2.2/specs/_attachments/C2PA_Specification.pdf)
- C2PA Implementation Guidance says C2PA "does not advocate for any specific soft binding technology." Because fingerprint matching is approximate, it recommends that credentials retrieved by fingerprint be presented to the user for **manual review**. — [C2PA 2.3 Guidance](https://spec.c2pa.org/specifications/specifications/2.3/guidance/Guidance.html)
- A Soft Binding API page exists for **spec 2.4**, which confirms a 2.4 version is published. — [C2PA Soft Binding API 2.4](https://spec.c2pa.org/specifications/specifications/2.4/softbinding/Decoupled.html). A security paper and a secondary page describe "Version 2.4 (April 2026)." — referenced via search summary of [arXiv 2604.24890](https://arxiv.org/pdf/2604.24890) (exact date not confirmed from the primary spec page)
- Conformance Program v0.2 (dated 31 July 2026) reportedly supports products implementing spec **2.2 and 2.4** (secondary source). — [unfurled.ai](https://unfurled.ai/resources/c2pa-conformance-program/) / [softwareseni](https://www.softwareseni.com/the-c2pa-trust-layer-in-2026-where-it-works-and-where-it-breaks/)

**Trust list and conformance**
- The C2PA Conformance Program soft-launched on 4 June 2025 at the CAI Summit and launched publicly in October 2025. The **Interim Trust List (ITL)** accepted new certificates until 31 Dec 2025 and was **frozen on 1 Jan 2026**; existing certificates remain valid for legacy support. As of early 2026 the official list was "not yet fully populated," and DigiCert and SSL.com were the confirmed conformant CAs. — [SoftwareSeni, "C2PA Trust Layer in 2026"](https://www.softwareseni.com/the-c2pa-trust-layer-in-2026-where-it-works-and-where-it-breaks/); [CASRAI guide](https://casrai.org/guides/c2pa-content-credentials-explained) (secondary)
- The official trust list is published as JSON in the `c2pa-org/conformance-public` repo. — [C2PA-TRUST-LIST.json](https://github.com/c2pa-org/conformance-public/blob/main/trust-list/C2PA-TRUST-LIST.json)
- A third-party checker reports **209 conforming products** as of 15 Sept 2026 (verify against C2PA's own list). — [gage.academy record](https://www.gage.academy/tools/content-provenance-checker/records/CPS-2026-0003-c2pa-conformance-program-and-trust-list)
- IPTC announced at its 2026 Spring Meeting that its WordPress signing tool passed C2PA conformance. — [IPTC](https://iptc.org/news/iptc-announces-passing-c2pa-conformance-program-at-the-2026-spring-meeting/)

**Device adoption**
- **Google Pixel 10** (Aug/Sept 2025; sources disagree on the date) signs photos natively and reportedly reached **Assurance Level 2**, the highest tier of the C2PA Conformance Program. Keys are generated and held in the **Titan M2** chip through Android StrongBox. One source says researchers found failure modes in Pixel 10's implementation shortly after launch. — [c2paviewer (Pixel 10)](https://c2paviewer.com/articles/google-c2pa-pixel-10); [c2pa.ai news](https://c2pa.ai/news/pixel-10); [lumethic phones list](https://www.lumethic.com/en/articles/smartphones-c2pa-content-credentials) (secondary/SEO-grade sources)
- **Samsung Galaxy S25** (2025) applies C2PA in practice only to **AI-edited images**, with a visible badge from Galaxy AI tools; it does not sign ordinary captures. — [lumethic phones list](https://www.lumethic.com/en/articles/smartphones-c2pa-content-credentials) (secondary)
- **Apple:** one source says no iPhone supports C2PA, and that the "iPhone 18 Pro" uses an opt-in, Apple-only provenance record that C2PA validators cannot read. Another says Apple has made no public C2PA commitment as of Oct 2026. The iPhone 18 Pro claim is **unverified**. — [lumethic](https://www.lumethic.com/en/articles/smartphones-c2pa-content-credentials); [zartis](https://www.zartis.com/beyond-the-eu-ai-act-the-provenance-standards-actually-being-adopted-in-production)
- **Vivo X300 Pro** is reportedly another phone that signs real captures (single source). — search summary citing [lumethic](https://www.lumethic.com/en/articles/smartphones-c2pa-content-credentials)
- Lists of cameras that sign at capture in 2026 exist, but are SEO-grade. — [lumethic cameras](https://www.lumethic.com/en/articles/cameras-with-c2pa-content-credentials); [Brevis setup guide](https://blog.brevis.network/2026/05/07/c2pa-setup-guide-turning-on-content-credentials-on-your-camera-or-phone/)
- **[background, not re-verified]** Leica M11-P (Oct 2023) was the first C2PA camera. Leica SL3-S added C2PA. Sony a1 II, a9 III and a7 IV gained Camera Authenticity through firmware and licence. Sony's solution records **3D depth information** at capture to detect re-photographed flat images. Canon EOS R1 and R5 Mark II support C2PA.

**Nikon Z6III incident (2025)**
- Nikon Rumors contributor "Horshack" showed that the Z6III's **Multiple Exposure (Overlay) mode** would combine a non-C2PA image with a C2PA capture (a lens-cap blank) and sign the composite. The result passed the CAI's online verifier. Nikon suspended its Nikon Authenticity Service and then **revoked all issued C2PA certificates** (Sept 2025). — [PetaPixel (suspension, 2025-09-05)](https://petapixel.com/2025/09/05/nikon-suspends-c2pa-functionality-on-the-z6-iii-due-to-authentication-issue); [Digital Camera World](https://www.digitalcameraworld.com/photography/photojournalism/nikon-revokes-all-c2pa-image-authenticity-certificates-after-major-vulnerability-exposed); [Nikon Rumors (2025-09-21)](https://nikonrumors.com/2025/09/21/nikon-sent-out-a-new-notice-informing-users-that-all-c2pa-certificates-issued-will-be-revoked.aspx/amp/)
- Validators accepted images from revoked cameras because the **default behaviour of available validation tools is not to check certificate revocation**. Nikon "can't fully solve" this alone. — [PetaPixel (2025-09-22)](https://petapixel.com/2025/09/22/nikon-cant-fully-solve-the-z6-iiis-c2pa-problems-alone/); [heise, "Lessons learnt"](https://heise.de/-10672949)
- Nikon's manual notes that if a user revokes a certificate without reconnecting to Nikon Imaging Cloud, the camera still shows it as valid. — [Nikon Z6III online manual](https://onlinemanual.nikonimglib.com/z6III/en/adding_c2pa_426.html)
- A Feb 2026 vendor article says the Nikon Authenticity Service was still suspended in early 2026 (single source; check before relying on it). — [c2paviewer](https://c2paviewer.com/articles/nikon-cameras-c2pa)

**Platforms and generators**
- A March 2026 journal article says Cloudflare, YouTube and others are starting to preserve and expose credentials, and that Cloudflare offers a "Preserve Content Credentials" option. — [ICJ 2026/1 "Content Credentials: Trust Issues…"](https://real.mtak.hu/238705/1/ICJ_2026_1_7.pdf)
- TikTok reportedly joined the C2PA steering committee in July 2026, and a secondary source claims it labelled more than 3 billion videos as AI-generated. Neither claim was verified against TikTok primary sources. — search summary citing [makeinfluence](https://www.makeinfluence.com/en/academy/content-credentials-c2pa-how-platforms-label-ai-assisted-content)
- OpenAI image outputs carry C2PA by default. In **May 2026** OpenAI reportedly paired C2PA with **Google SynthID** watermarking and launched a public verification tool (secondary; not confirmed with an OpenAI primary source). — search summary citing [untrainable.org](https://untrainable.org/en/tools/c2pa/) / [makeinfluence](https://www.makeinfluence.com/en/academy/content-credentials-c2pa-how-platforms-label-ai-assisted-content)
- Most major platforms, including Instagram and X, reportedly **strip signed metadata on upload** even when they read it first to apply their own label. WhatsApp and Facebook re-encode it away. — [makeinfluence](https://www.makeinfluence.com/en/academy/content-credentials-c2pa-how-platforms-label-ai-assisted-content); [RecurPost "what platforms keep"](https://blog.recurpost.com/c2pa-content-credentials-what-platforms-keep-on-upload/)
- **[background, not re-verified]** LinkedIn has shown a "CR" Content Credentials icon on images since 2024. Meta's "AI info" labels read C2PA and IPTC metadata. YouTube added a "Captured with a camera" label for C2PA-signed video in late 2024. Adobe Firefly signs all outputs. Google added C2PA to Search/Ads "About this image" and signs Imagen and Gemini outputs, in addition to SynthID.

**Academic critiques (2026)**
- Golaszewski, Krawetz, Sherman et al. (arXiv 2604.24890, 27 Apr 2026) present what they call the first formal-methods analysis of C2PA's core protocols. They conclude the specs "fail to meet their stated security goals," "may mislead users, platforms, and policymakers," and should not yet be relied on for high-stakes uses (journalism, legal evidence, financial disclosures). They report that version 2.4 "does not address any of our concerns." — [arXiv 2604.24890](https://arxiv.org/abs/2604.24890)
- "Authenticated Contradictions from Desynchronized Provenance and Watermarking" (arXiv 2603.02378) studies cases where a C2PA manifest and a watermark disagree and each still validates (title-level only; not read in full). — [arXiv 2603.02378](https://arxiv.org/pdf/2603.02378)
- "Editing Away the Evidence" (arXiv 2603.12949) covers diffusion-based editing as a failure mode of robust watermarking (title-level only). — [arXiv 2603.12949](https://arxiv.org/pdf/2603.12949)

### Inferences
- The Nikon case is the canonical lesson: a valid signature proves only that a key signed something. It does not prove the pixels came from photons, and it is meaningless without revocation checking. An "Artificial General Detector" verifier must check revocation (OCSP/CRL), the trust-list version, and the conformance assurance level, and must not show a green tick on signature validity alone.
- Coverage of authentic capture is still a small minority of images: Pixel 10 plus some pro cameras, with Samsung covering AI edits only and no iPhone. The absence of credentials therefore cannot signal "fake" for years. Provenance is a positive-evidence signal only.

### Gaps
- No itemized official 2.2→2.3→2.4 changelog was retrieved. The 2.4 release date (April 2026) comes from secondary sources.
- No primary confirmation of the TikTok steering-committee or 3-billion figure, of OpenAI's May 2026 SynthID pairing, or of Apple's alleged iPhone 18 Pro provenance feature.
- Pixel 10 "failure modes" were mentioned but not identified.
- Current Nikon status (whether the service has been re-enabled with new certificates) is unknown after Feb 2026.

## 2. Developer tooling: c2pa-rs, c2pa-python, c2pa-js, verify tools, CAWG identity, trust list

### Takeaway
The open-source stack is mature and centred on the Rust SDK (c2pa-rs), with Python, JS and C bindings, a CLI (c2patool), and Adobe's TrustMark watermark plus a soft-binding resolution API. To build a verifier, a developer should validate against the official C2PA trust list JSON (plus the frozen ITL for legacy content), enable revocation checking, and fall back to soft-binding lookup when no manifest is present.

### Cited Findings
- The official trust list JSON is available for direct ingestion in verifiers. — [c2pa-org/conformance-public trust list](https://github.com/c2pa-org/conformance-public/blob/main/trust-list/C2PA-TRUST-LIST.json)
- ITL frozen 1 Jan 2026; legacy certificates still honoured. — [SoftwareSeni](https://www.softwareseni.com/the-c2pa-trust-layer-in-2026-where-it-works-and-where-it-breaks/)
- **Adobe soft-binding resolution workflow:** extract the TrustMark watermark ID with the TrustMark API (Python, Rust or JS), then query the Adobe Content Credentials Cloud `/matches/byContent` route with the base64 watermark string prefixed by `2*` as the hint, to recover the manifest IDs of stripped images. — [Adobe CAI Soft Binding API docs](https://developer.adobe.com/cai-soft-binding-api)
- The C2PA-standard Soft Binding Resolution API exposes `/matches/byBinding`, which takes a soft-binding value and returns manifest identifiers. — [C2PA Soft Binding API (2.1 draft)](https://spec.c2pa.org/specifications/specifications/2.1/softbinding/Decoupled.html); [2.3](https://spec.c2pa.org/specifications/specifications/2.3/softbinding/Decoupled.html)
- TrustMark has a code example that embeds the random watermark identifier into the C2PA manifest as a soft-binding assertion. — [opensource.contentauthenticity.org TrustMark + C2PA](https://opensource.contentauthenticity.org/docs/trustmark/c2pa/)
- Validation tools do not check revocation by default (from the Nikon incident), so revocation must be explicitly enabled or implemented. — [PetaPixel](https://petapixel.com/2025/09/22/nikon-cant-fully-solve-the-z6-iiis-c2pa-problems-alone/)
- **[background, not re-verified]** Repos: `contentauth/c2pa-rs` (Rust SDK; crate `c2pa`), `contentauth/c2patool` (CLI, now inside the c2pa-rs repo), `contentauth/c2pa-python`, `contentauth/c2pa-js` / `c2pa-web` (WASM), `contentauth/c2pa-c`, `contentauth/c2pa-node`. Adobe's web verifier is contentcredentials.org/verify. Settings in c2pa-rs let developers load trust anchors (`trust.trust_anchors`, `trust.allowed_list`) and turn on OCSP fetching. **CAWG identity assertion** (Creator Assertions Working Group, moved under the Decentralized Identity Foundation in 2025) binds a named actor to a manifest through X.509 or W3C Verifiable Credentials. It supports "identity claims aggregation" (e.g., verified social accounts via Adobe's Connected Identities) and is supported in c2pa-rs under the `cawg` modules.

### Inferences
- Practical verifier pipeline: (1) parse the manifest with c2pa-rs or c2pa-python; (2) validate the signature chain against the official trust list, plus the ITL for content signed before 2026; (3) check OCSP revocation and timestamps (TSA); (4) read assertions (actions, `c2pa.ai_generative` digitalSourceType, CAWG identity); (5) if there is no manifest, decode a watermark (TrustMark, SynthID detector where available) and query soft-binding resolvers; (6) treat fingerprint-recovered manifests as "candidate, needs review," per C2PA guidance.

### Gaps
- Current c2pa-rs version numbers, 2026 API changes, and the CAWG spec version were not verified this session. Check the GitHub releases pages directly.

## 3. Zero-knowledge and cryptographic proofs of image edits

### Takeaway
ZK proofs that a published image is a permitted transformation (crop, resize, colour/grayscale) of a signed capture are feasible on real camera-sized images. VerITAS does this for 30 MP in about 3–13 minutes of proving at about $0.13–0.54 on AWS, with verification under a second. The 2025–2026 frontier is shifting toward privacy-preserving redaction (ZK in place of GPS or other assertions) and embedding proofs inside C2PA manifests. There is still no production deployment.

### Cited Findings
- **VerITAS** (Trisha Datta, Binyi Chen, Dan Boneh; Stanford; IACR ePrint 2024/1066, received 2024-07-01, revised 2025-04-15) uses zk-SNARKs to prove that only permitted edits were applied to a signed photo, so verifiers need not trust editing software. It introduces a proof system for knowledge of a valid signature over large witness data. On roughly 30 MP (90 MB) images: proving takes **just over 13 min (~$0.54 AWS)** when the signer is weak (a camera), **just over 3 min (~$0.13)** with a stronger signer, and **verification takes under 1 s**. — [ePrint 2024/1066](https://eprint.iacr.org/2024/1066) ([PDF](https://eprint.iacr.org/2024/1066.pdf))
- **ZK-Disclosure** (ACSAC Workshops 2025) combines C2PA with zk-SNARKs. It derives a non-revealing image fingerprint, generates a succinct integrity proof, and embeds it in C2PA-compliant metadata for privacy-preserving digital evidence. — [IEEE CSDL](https://www.computer.org/csdl/proceedings-article/acsac-workshops/2025/453600a309/2eOZVdGrvLW)
- **Towards Trustless Provenance** (IACR ePrint 2025/1024) describes on-chain media verification. Its VIMz protocol proves that an image results from applying a specific transformation to another image. — [ePrint 2025/1024](https://eprint.iacr.org/2025/1024.pdf)
- **Soft Redaction of Image Provenance via ZK Proofs** (Awan and Collomosse; arXiv 2608.07063, 2026) replaces sensitive C2PA assertions with ZK proofs. Its proof of concept proves capture near a public reference point without revealing exact GPS, with a **768-byte proof** that fits in C2PA manifests. — [arXiv 2608.07063](https://arxiv.org/abs/2608.07063)
- A US patent titled "System for verifying edited image" (US 12430472) exists in this space (assignee and claims not reviewed). — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12430472)
- **[background, not re-verified]** **PhotoProof** (Naveh and Tromer, IEEE S&P 2016) was the first proof-carrying-data scheme for image authentication with permissible transformations; it was practical only for tiny images (e.g., 128×128) with proving in minutes. **ZK-IMG** (Kang, Hashimoto, Stoica, Sun; arXiv 2211.04775, 2022) used halo2 to prove chains of transformations on HD images while hiding the original. VerITAS's key idea is a lattice/Poseidon-style hash proven inside the SNARK, so the camera signs a SNARK-friendly hash of the image rather than SHA-256.

### Inferences
- The main deployment blocker is the camera side: VerITAS's faster mode requires the signer to compute a SNARK-friendly hash, which C2PA cameras currently do not do (they sign SHA-256 hard bindings). A C2PA assertion type such as "ZK-friendly hash of pixels" would be a concrete standards contribution.
- ZK edit proofs solve "is this a legitimate crop of a signed capture" but not the analog hole (a signed capture of a fake scene). They complement hardware attestation; they do not replace it.

### Gaps
- No 2026 benchmark beyond VerITAS for full-resolution proving, and no GPU or zkVM numbers (e.g., SP1, RISC Zero) were found. Video-edit ZK proofs were not found. ZK-IMG performance numbers were not re-verified.

## 4. Hardware roots of trust, attested capture apps, and the analog hole

### Takeaway
Capture signing has moved into secure hardware: Pixel 10 holds keys in Titan M2 (StrongBox) and reached C2PA Assurance Level 2. Attested-capture apps (Truepic, ProofMode, Numbers Protocol) use OS-level key attestation. The analog hole (photographing a screen or print, or feeding synthetic frames upstream of the sensor) remains the fundamental unsolved attack. Countermeasures are depth sensing, Sony's 3D depth capture, and multispectral or sensor-noise checks, but no standardized C2PA "scene is 3D" assertion was confirmed.

### Cited Findings
- Pixel 10 keys are generated and stored in the Titan M2 security chip through Android StrongBox, with C2PA Assurance Level 2. — [c2paviewer](https://c2paviewer.com/articles/google-c2pa-pixel-10)
- Galaxy S25 uses a secure processing unit to sign. — [lumethic](https://www.lumethic.com/en/articles/smartphones-c2pa-content-credentials)
- The Nikon Z6III exploit shows that firmware features (multiple exposure) can launder non-authentic pixels into a signed output, even with keys in secure hardware. — [PetaPixel](https://petapixel.com/2025/09/05/nikon-suspends-c2pa-functionality-on-the-z6-iii-due-to-authentication-issue)
- An industry write-up describes a "verifiable capture stack" coming into focus (secondary; not read in full). — [proofstreet.xyz](https://www.proofstreet.xyz/the-verifiable-capture-stack-comes-into-focus/)
- **[background, not re-verified]** Truepic (Lens SDK, Qualcomm Snapdragon partnership for TEE-based C2PA signing since Snapdragon 8 Gen 3); ProofMode (Guardian Project; open-source, uses Android hardware-backed keys and OpenPGP plus C2PA; in collaboration with WITNESS); Numbers Protocol (Capture / "Capture Cam" app, registers asset hashes on the Numbers blockchain); Sony Camera Verify, a 2025 web service, with Sony cameras capturing 3D depth information at the sensor to flag re-photographed flat targets. Research on re-photography detection uses moiré patterns, depth maps or LiDAR (iPhone Pro), and multispectral sensing.

### Inferences
- For "verify the real," capture-time sensor attestation should include scene-geometry evidence (depth or LiDAR, multi-frame parallax) signed together with pixels, so that a screen re-photo fails a "planar scene" test. This is a promising differentiator, but it is not standardized in C2PA (not confirmed).
- Assurance Level 2 shows that C2PA now grades device security. A detector should weight provenance confidence by assurance level, not treat all signatures equally.

### Gaps
- No 2025–2026 primary source on Truepic, ProofMode or Numbers releases was fetched. No quantitative data on analog-hole attack success rates against Pixel 10 or Sony depth checks was found. The C2PA Conformance assurance-level definitions were not retrieved from the primary source.

## 5. Proof of personhood and human attestation for authorship

### Takeaway
World ID is the most scaled proof-of-personhood system (reported 18M+ Orb-verified people). In 2026 it pivoted to binding humans to AI agents (AgentKit, March 2026) and to anti-deepfake face checks. No found source describes production use of proof of personhood to attest human authorship of text. That link (e.g., a CAWG identity assertion backed by a personhood credential) remains an open design opportunity.

### Cited Findings
- World launched **AgentKit** (March 2026), which lets verified World ID holders delegate their ID to AI agents as cryptographic proof of the human behind them. One human can delegate to unlimited agents, and platforms can rate-limit per human. — [The Register, 2026-03-17](https://www.theregister.com/2026/03/17/worldcoin_identity_ai_agents_whatever/); [ID Tech Wire](https://idtechwire.com/world-id-launches-agent-kit-to-link-iris-verified-identity-to-ai-agents/)
- World uses Coinbase's open protocol (x402) to verify humans behind agent transactions. — [Decrypt](https://decrypt.co/361323)
- April 2026: World partnered with Zoom (anti-deepfake), Shopify and retail. — [Axios, 2026-04-17](https://axios.com/2026/04/17/worldcoin-zoom-shopify-retail-partnership)
- Oct 2026: "proof-of-human tools aimed at agentic commerce." — [Semafor, 2026-10-23](https://www.semafor.com/article/10/23/2026/ai-startup-world-launches-proof-of-human-tools-aimed-at-agentic-commerce)
- More than 18M people in 160 countries are reportedly Orb-verified. World also offers lower verification tiers. Its **Deep Face / Face Auth** do private 1:1 comparisons of a live selfie against the Orb-captured image to fight deepfakes. World warns that facial recognition alone "is probably going to break." — [Computerworld](https://www.computerworld.com/article/4160511/world-id-expands-its-proof-of-human-vision-for-the-ai-era.html); [TechRadar](https://www.techradar.com/ai-platforms-assistants/the-face-thing-is-probably-going-to-break-sam-altman-backed-firm-warns-ai-will-soon-outgrow-facial-recognition-but-says-its-proof-of-human-system-world-id-could-be-part-of-the-solution)
- Critics argue private-sector control of personhood is dystopian and should rest with public bodies. — [The Register](https://www.theregister.com/2026/03/17/worldcoin_identity_ai_agents_whatever/)
- **[background, not re-verified]** Humanity Protocol uses palm-vein and palm-print scanning with ZK proofs to issue personhood credentials. Passkeys (FIDO2/WebAuthn) prove control of a device-bound key, not personhood or uniqueness. Personhood credentials ("PHCs") were proposed in an Aug 2024 multi-institution paper (Adler et al., arXiv 2408.07892).

### Inferences
- Text has no pixels to watermark robustly, and EU rules exempt short text. The only strong "this human wrote this" signal is therefore an attestation: a signature by a personhood-backed key at publish time, carried as a CAWG identity assertion or a W3C VC. This proves accountability (a human vouched for it), not that no AI was used. Product claims must be careful here.
- AgentKit's "unlimited delegation" means a World ID signature cannot distinguish human-written from agent-written content. The delegation chain would need to be recorded explicitly.

### Gaps
- No source found on proof-of-personhood-signed text or articles in production. No 2026 Humanity Protocol data was retrieved. No standard linking passkeys to CAWG was found.

## 6. Regulation driving adoption

### Takeaway
Regulation is now the main adoption engine. EU Article 50 applies from 2 Aug 2026, with a final Code of Practice (about 190 signatories) requiring at least two machine-readable marking layers and a free detection mechanism; interoperable watermark detection is due by 2 Feb 2027. China's labelling measures plus GB 45438-2025 (in force 1 Sept 2025) mandate explicit and implicit (metadata) labels and platform verification. California SB 942 as amended by AB 853 became operative 2 Aug 2026, with platform duties from 2027 and capture-device duties from 2028. Indonesia (Komdigi) is still drafting: its AI Perpres was unsigned as of the sources, and an AI-labelling ministerial regulation is planned to follow.

### Cited Findings
**EU**
- Article 50 obligations apply from **2 August 2026**. The Code has Section 1 (providers: marking and detection) and Section 2 (deployers: labelling deepfakes and AI text). — [EC Code of Practice page](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content); [EC Art. 50 FAQ](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act)
- The second draft kept a two-layer approach (secured metadata plus watermarking) with optional fingerprinting and logging, and removed the "AI-generated vs AI-assisted" taxonomy. — [EC second draft](https://digital-strategy.ec.europa.eu/en/library/commission-publishes-second-draft-code-practice-marking-and-labelling-ai-generated-content); first draft coverage: [Jones Day, Jan 2026](https://www.jonesday.com/en/insights/2026/01/european-commission-publishes-draft-code-of-practice-on-ai-labelling-and-transparency)
- Final Code (per Paul Weiss): **at least two machine-readable techniques** (e.g., signed metadata plus imperceptible watermark) for audio, image, video and text. Providers must prohibit users from stripping metadata. A single technique is allowed for free-form text and for closed physical products. **Text under 200 tokens is exempt** from watermarking. Providers must offer a **detection mechanism**, free in principle; providers with fewer than 1M monthly users may charge for high volume, and access is free for regulators, media, fact-checkers, researchers and civil society. Forensic detection of stripped content is optional. **Watermark-detection interoperability is due by 2 Feb 2027** (via query routing, an embedded signpost, or a shared provider-agnostic solution). The Code provides three EU icons for deployer labels. Article 50 Guidelines were published **20 July 2026**, and about **190 organisations** had signed as of 31 July. The Digital Omnibus deferred Art. 50(2) for systems already on the market to **2 Dec 2026**. — [Paul Weiss memo](https://www.paulweiss.com/insights/client-memos/eu-finalises-transparency-rules-for-ai-generated-content); [Legal500](https://www.legal500.com/intelligence/european-union/technology/european-commission-publishes-final-code-of-practice-on-marking-and-labelling-ai-generated-content)
- Content placed on the market before 2 Aug 2026 needs no retroactive marking. Non-signatories may face more information requests. — [EC FAQ](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act); [EC signing FAQ](https://digital-strategy.ec.europa.eu/en/faqs/signing-code-practice-transparency-ai-generated-content)
- A third-party guide gives a final Code date of 10 June 2026 (unverified; conflicts with no other primary date found). — search summary

**China**
- The Measures for Labeling AI-Generated Synthetic Content plus mandatory standard **GB 45438-2025** took effect on **1 Sept 2025**. They require **explicit labels** (visible text or voice) and **implicit labels** (metadata with provider name, content ID and similar). Distribution platforms must verify implicit metadata and add prominent reminders on unlabelled or suspected AI content. — [Loeb & Loeb](https://www.loeb.com/en/insights/publications/2025/03/chinas-ai-labeling-measures-and-mandatory-national-standards-take-effect-september-1); [Inside Privacy](https://insideprivacy.com/international/china/china-releases-new-labeling-requirements-for-ai-generated-content); [Caixin, 2025-09-03](https://www.caixinglobal.com/2025-09-03/china-enforces-ai-content-labeling-rules-to-curb-misuse-102358308.html)
- In 2026 authorities moved to active enforcement. Beijing reported that 68 major tech firms had implemented visible and embedded labels by the first anniversary. — [China Briefing](https://www.china-briefing.com/news/china-ai-regulation-2026-enforcement-guidance-compliance/); [People's Daily, 2026-02-10](https://en.people.cn/n3/2026/0210/c90000-20424448.html)

**California**
- AB 853 moved SB 942's operative date from 1 Jan 2026 to **2 Aug 2026**. Large online platforms (more than 2M monthly users) must detect and display provenance data from **1 Jan 2027**. Capture-device makers face duties for devices first produced for CA sale on or after **1 Jan 2028**. — [CalMatters Digital Democracy, AB 853](https://calmatters.digitaldemocracy.org/bills/ca_202520260ab853); [aicomplianceatlas](https://aicomplianceatlas.com/law/california-sb-942)
- Secondary trackers claim further 2026 amendments: **SB 1000** removing the 1M-user threshold for covered providers, and **AB 2713** rewriting platform duties, with amendments effective 30 Sept 2026. **Unverified** against chaptered text. — [ailawsbystate](https://www.ailawsbystate.com/blog/california-ai-transparency-act-sb-942); [CASRAI](https://casrai.org/news/california-sb-942-ai-transparency-act-effective-august-2026); [Verda](https://verda.ai/compliance/california-sb-942/)

**Indonesia (Komdigi)**
- In Jan 2026 the Komdigi minister said AI regulation was a 2026 priority. Two frameworks were in preparation: a **Perpres on the National AI Roadmap** (2026–2029) and AI safety and ethics guidelines. Drafts were completed in 2025 and submitted to the President. — [Indonesia Business Post](https://indonesiabusinesspost.com/5992/cyber-and-espionage/indonesia-prioritizes-ai-regulation-in-2026-says-communications-minister); [Digital Policy Alert](https://digitalpolicyalert.org/event/42278-ministry-of-communication-and-digital-affairs-announced-completion-of-drafting-of-presidential-regulation-to-govern-artificial-intelligence-utilisation)
- The first ministerial regulation after the Perpres is to require platforms to apply **labels or watermarks** to AI content. In Oct 2026 Deputy Minister Nezar Patria said Komdigi was **still studying** the labelling rule. — [Digital Policy Alert (labelling)](https://digitalpolicyalert.org/event/44768-ministry-of-communication-and-digital-affairs-drafts-order-on-the-labelling-of-ai-generated-content); [transformasi.ai](https://www.transformasi.ai/news/komdigi-ai-content-labelling-rule-deepfakes); [theindotek](https://theindotek.com/insights/indonesia-ai-content-labelling-rule-komdigi-what-to-prepare)

### Inferences
- The EU's 2 Feb 2027 watermark-interoperability deadline and California's 2027 platform duty create near-term demand for a provider-agnostic "detect any mark" router. That is exactly the role an Artificial General Detector could fill (query routing across SynthID, TrustMark, C2PA manifests and others).
- China's "implicit label = metadata" approach is fragile against stripping, but platform verification duties partially offset it.
- For Indonesia, the rule is not yet binding as of Oct–Dec 2026. Building for the EU two-layer standard is the safest forward-compatible bet.

### Gaps
- The exact final-Code publication date and the official signatory list were not confirmed from EC primary pages. There are no specific Chinese penalty cases. California SB 1000/AB 2713 were not verified. Whether Indonesia's AI Perpres was signed before Dec 2026 is unknown.

## 7. Breakthrough ideas for durable provenance that survives screenshots and re-encoding

### Takeaway
The consensus architecture is "durable Content Credentials": a hard-bound signed manifest, plus an imperceptible watermark (e.g., TrustMark, SynthID) and/or a perceptual fingerprint as soft bindings, plus a manifest repository queried through the C2PA Soft Binding Resolution API. The EU Code effectively mandates two layers. The open problems are watermark robustness against diffusion editing and regeneration, desynchronization attacks where manifest and watermark disagree, fingerprint false matches, and repository trust and governance.

### Cited Findings
- 2.3 added the Soft Binding Resolution API and ingredient fields for recovery. Durable credentials are defined as soft-bound and repository-discoverable. — [C2PA 2.3](https://spec.c2pa.org/specifications/specifications/2.3/specs/C2PA_Specification.html); [C2PA 2.2](https://spec.c2pa.org/specifications/specifications/2.2/specs/_attachments/C2PA_Specification.pdf)
- The C2PA soft-binding algorithm list (on GitHub) held **53 entries: 44 watermarks and 9 fingerprints** as of a Sept 2026 snapshot. An open-licence benchmark of watermarks and fingerprints as soft bindings across image, audio and video exists (arXiv 2610.04151). — [arXiv 2610.04151](https://arxiv.org/pdf/2610.04151)
- TrustMark: MIT-licensed, on the C2PA approved watermark list, pixel-only, works down to about 150 px on the short side, encodes a random ID used as the soft-binding key. — [TrustMark FAQ](https://raw.githubusercontent.com/adobe/trustmark/main/FAQ.md); [CAI open-source docs](https://opensource.contentauthenticity.org/docs/trustmark/c2pa/)
- Adobe Content Credentials Cloud acts as a manifest repository with a `/matches/byContent` lookup. — [Adobe CAI Soft Binding API](https://developer.adobe.com/cai-soft-binding-api)
- Fingerprint-based recovery should go to manual review because matching is approximate. — [C2PA Guidance 2.3](https://spec.c2pa.org/specifications/specifications/2.3/guidance/Guidance.html)
- Broadcast media provenance combining metadata, watermarking and cryptography has been demonstrated (2024, older). — [arXiv 2405.12336](https://arxiv.org/pdf/2405.12336)
- Attack literature: desynchronized provenance plus watermark gives "authenticated contradictions" — [arXiv 2603.02378](https://arxiv.org/pdf/2603.02378). Diffusion edits defeat robust watermarks — [arXiv 2603.12949](https://arxiv.org/pdf/2603.12949). An argument to rethink watermarks as ecosystem oversight rather than forensics — [arXiv 2608.07337](https://arxiv.org/pdf/2608.07337).
- Platform recompression makes end-to-end metadata preservation unrealistic (reported June 2026 RAND analysis; not directly verified). — search summary; see [ICJ 2026](https://real.mtak.hu/238705/1/ICJ_2026_1_7.pdf) for the platform-stripping discussion

### Inferences
- Breakthrough candidates for the AGD project:
  1. **Federated soft-binding resolver.** One query fans out to all C2PA repositories and watermark detectors. This aligns with the EU Feb 2027 interoperability requirement.
  2. **Signed-watermark binding.** Make the watermark payload a short MAC or signature-derived ID tied to the manifest hash, so desynchronization attacks are detectable. This addresses the arXiv 2603.02378 class of attack.
  3. **ZK-friendly capture hashes**, so VerITAS-style edit proofs can attach to screenshots or crops recovered through soft binding.
  4. **Scene-geometry attestation** (depth or LiDAR signed at capture) against the analog hole.
  5. **Personhood-backed CAWG identity** for text, where watermarking is weak or exempt.
- Any fingerprint-based recovery must report a confidence score, not a binary verdict.

### Gaps
- No quantitative robustness numbers for TrustMark or SynthID under screenshot plus JPEG plus resize were retrieved this session (the arXiv 2610.04151 benchmark likely has them; it was not read). Governance and trust of third-party manifest repositories (who may run one, how they are audited) was not found.
