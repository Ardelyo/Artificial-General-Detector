# AGD 3.0: Desain Sistem "Mesin Bukti" untuk Artificial General Detector

**Status:** Draf desain v1 · **Tanggal:** 2026-12-01
**Dasar:** [Audit & Konsep AGD](../../reports/AGD_Audit_and_General_Detector_Concept.md) · [Laporan riset breakthrough](../../../reports/Artificial%20general%20detector%20breakthroughs.md)

---

## 1. Konsep dalam satu halaman

**AGD 3.0 bukan classifier "AI atau bukan". AGD 3.0 adalah mesin bukti (evidence engine).** Untuk setiap konten (teks, kode, gambar, dokumen, video, suara, musik) dan setiap aktor (akun, sesi, agen, kampanye), AGD mengumpulkan bukti yang terukur dan menampilkannya dalam satu laporan yang jujur.

Riset menunjukkan tiga fakta yang menjadi fondasi desain ini:

1. **Deteksi satu item punya batas matematis.** Rumusnya TPR ≤ FPR + TV. Model apa pun tidak bisa melewatinya. Bukti justru menguat secara eksponensial saat dikumpulkan dari banyak unit: kalimat → dokumen → akun → kampanye.
2. **Satu-satunya pilar yang tidak melemah di era AGI adalah tanda tangan kriptografis atas konten asli** (C2PA, kunci perangkat, identitas agen). Memalsukan tanda tangan butuh kunci, bukan generator yang lebih pintar.
3. **Validitas dan kekuatan bisa dipisahkan.** Setiap skor detector dikalibrasi terhadap korpus manusia yang dibekukan, lalu diubah menjadi *e-value*. Dengan cara ini tingkat salah tuduh dijamin ≤ α, **sebagus atau sejelek apa pun detector-nya**. Detector yang lebih baik hanya menambah kekuatan (power), tidak pernah merusak jaminan itu.

Akibatnya, output AGD **tidak pernah berbunyi "ini buatan manusia"** kecuali ada provenance yang terverifikasi. Output AGD selalu salah satu dari tiga:

- **"Ada bukti AI pada tingkat α"**, disertai peta segmen dan estimasi porsi mesin.
- **"Tidak ditemukan bukti pada tingkat α"**.
- **"Abstain"**, disertai alasannya.

## 2. Prinsip desain (mengikat semua sub-proyek)

| # | Prinsip | Konsekuensi teknis |
|---|---------|--------------------|
| P1 | **Bukti, bukan vonis** | Semua expert menghasilkan e-value terkalibrasi, bukan probabilitas mentah. |
| P2 | **Tidak ada label "manusia" tanpa bukti autentik** | Skor rendah = `NO_EVIDENCE`. Hanya provenance terverifikasi yang boleh menghasilkan status autentik. |
| P3 | **Null manusia yang beku** | Setiap expert × domain punya korpus kalibrasi manusia ber-timestamp (teks diutamakan dari sebelum 2022). Domain yang tidak dikalibrasi akan abstain, tanpa fallback diam-diam. |
| P4 | **Akumulasi lintas unit** | Unit analisis bertingkat (kalimat→dokumen→akun→kampanye; frame→klip→kanal). Ledger menggabungkan e-value sesuai aturan ketergantungan (§5.4). |
| P5 | **Verifikasi yang asli** | Router provenance berjalan pertama: C2PA dengan cek revokasi, CAWG, GB 45438, Web Bot Auth. |
| P6 | **Abstain adalah jawaban yang benar** | Ada empat pemicu: domain tidak terkalibrasi, input terlalu pendek, out-of-distribution, dan tingkat edit di atas batas kontaminasi. |
| P7 | **Adil per kelompok** | Kalibrasi dilakukan per bahasa × register × kodek × platform. FPR dilaporkan per slice (Indonesia formal/informal, penutur non-native). |
| P8 | **Bisa direproduksi** | Versi preprocessing, versi model, hash korpus, dan α dicatat di setiap laporan. Loader data gagal secara keras (fail loudly) bila data tidak ada. |
| P9 | **Positif kuat, negatif lemah** | Watermark/tanda tangan yang cocok = bukti kuat. Watermark yang tidak ditemukan = e-value 1, yaitu tidak memberi informasi. |
| P10 | **MLLM sebagai orkestrator yang wajib mengutip** | Setiap klaim harus menunjuk output tool, region, atau timestamp. Vonisnya hanya satu e-value di ledger. |

## 3. Arsitektur sistem

```
                    ┌────────────────────────────────────────────────────────────┐
  API / SDK / Web ─▶│ L0 INGEST: magic bytes, batas ukuran streaming, decode       │
                    │ (ffmpeg / pymupdf / Pillow), demux komposit, SHA-256 + pHash│
                    └───────────────┬────────────────────────────────────────────┘
                                    │ EvidenceBundle (bagian per modalitas + metadata)
      ┌──────────────────┬──────────┼──────────────────┬──────────────────────┐
      ▼                  ▼          ▼                  ▼                      ▼
┌───────────┐   ┌──────────────┐ ┌────────────────┐ ┌──────────────────┐ ┌───────────────┐
│L1 VERIFY- │   │L2 WATERMARK  │ │L3 PASSIVE      │ │L4 ORCHESTRATOR   │ │L5 CONTEXT     │
│THE-REAL   │   │ROUTER        │ │EXPERTS         │ │(open VLM/LLM)    │ │TIER           │
│C2PA+OCSP  │   │decoder open  │ │text·code·image │ │memanggil tool,   │ │akun/sesi/     │
│CAWG       │   │+cek payload  │ │doc·video·speech│ │cek lintas-modal, │ │kampanye,      │
│GB 45438   │   │API vendor    │ │music           │ │wajib sitasi      │ │atribusi,      │
│WebBotAuth │   │soft-binding  │ │→ skor + segmen │ │                  │ │diversity      │
│TAP/AP2    │   │resolver      │ │  + embedding   │ │                  │ │collapse, graf │
└─────┬─────┘   └──────┬───────┘ └───────┬────────┘ └────────┬─────────┘ └──────┬────────┘
      │ jalur          │ e-value         │ skor mentah       │ e-value          │ e-value
      │ autentisitas   │ asimetris       ▼                   │                  │
      │                │        ┌──────────────────┐         │                  │
      │                │        │ L6 KALIBRASI     │◀── korpus manusia beku   │
      │                │        │ conformal p →    │    per (expert, domain)    │
      │                │        │ e-value + OOD +  │                            │
      │                │        │ abstain          │                            │
      │                │        └────────┬─────────┘                            │
      ▼                ▼                 ▼                   ▼                  ▼
   ┌──────────────────────────────────────────────────────────────────────────────┐
   │ L7 EVIDENCE LEDGER: e-value per unit, aturan mean/produk sesuai dependensi,  │
   │ anytime-valid (Ville), α per use case (triase 1e-2, keputusan 1e-4)          │
   └───────────────────────────────────┬──────────────────────────────────────────┘
                                       ▼
   ┌──────────────────────────────────────────────────────────────────────────────┐
   │ L8 REPORT agd.report/1: band, e-value, p-value, peta segmen, porsi mesin,     │
   │ distribusi lineage, status autentik, alasan abstain, slice kalibrasi, versi  │
   └──────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Tanggung jawab tiap lapis

- **L0 Ingest.** Tidak pernah memercayai MIME dari klien. Batas ukuran ditegakkan *saat streaming*. File komposit dipecah per modalitas, dan setiap bagian membawa referensi ke bagian induknya untuk keperluan cek lintas-modal.
- **L1 Verify-the-real.** Ini jalur terpisah dari e-value AI. Outputnya `AuthenticityStatus`: `VERIFIED` (tanda tangan valid, sertifikat tidak dicabut, rantai dikenal), `INVALID`, atau `ABSENT`. `ABSENT` tidak pernah dipakai sebagai bukti apa pun.
- **L2 Watermark router.** Registry decoder dipilih berdasarkan modalitas dan kunci yang diketahui. Hit yang cocok dengan *expected payload* menghasilkan e-value tinggi yang dibatasi oleh risiko spoofing yang tercatat (misalnya KGW-family). Hit tanpa cek payload tidak diterima. Miss menghasilkan e-value 1.
- **L3 Passive experts.** Ada satu layanan per modalitas dengan kontrak `Expert.analyze() → ExpertOutput`. Backbone dipakai bersama (LLM, DINOv3, XLS-R) dengan head ringan di atasnya.
- **L4 Orchestrator.** VLM open-weight memanggil tool L1–L3, memeriksa konsistensi (sinkronisasi audio-visual, caption↔gambar, fisika, cahaya), dan menulis penjelasan. Klaim tanpa sitasi akan dibuang. Teks di dalam media disanitasi untuk melawan serangan tipografis.
- **L5 Context tier.** Mengakumulasi bukti lintas posting, sesi, dan akun. Statistik keragaman (Route 3), sinkroni graf, dan atribusi lineage dengan kelas "unknown".
- **L6 Kalibrasi.** Memetakan skor mentah ke conformal p-value terhadap null manusia, lalu ke e-value (§5). Juga deteksi OOD dan abstain.
- **L7 Ledger.** Menggabungkan e-value antar expert dan antar unit tanpa merusak jaminan α.
- **L8 Report.** Skema JSON stabil dengan versi, plus tampilan manusia (heatmap, timeline, kartu bukti).

## 4. Kontrak data

### 4.1 `ExpertOutput` (keluaran setiap expert, sebelum kalibrasi)

| Field | Tipe | Makna |
|---|---|---|
| `expert_id`, `expert_version` | str | Identitas dan versi expert. Versi berubah setiap kali model atau preprocessing berubah. |
| `raw_score` | float (harus finite) | Semakin tinggi semakin mirip AI. Arah ini wajib sama untuk semua expert. |
| `n_units` | int ≥ 0 | Panjang efektif: kata, detik, frame, atau piksel. Dipakai untuk aturan abstain. |
| `segments` | list[Segment] | Lokalisasi (`start`, `end`, `unit`, `score`). |
| `embedding` | list[float] \| null | Representasi untuk deteksi OOD. |
| `features` | dict[str, float] | Fitur yang bisa dijelaskan, untuk kartu bukti. |

### 4.2 `Band` (urutan dari kuat ke lemah)

| Band | Syarat | Arti bagi pengguna |
|---|---|---|
| `STRONG_AI_EVIDENCE` | E ≥ 1/α_keputusan (default 10⁴) | Bukti cukup untuk proses yang menyangkut orang, tetap dengan review manusia. |
| `AI_EVIDENCE` | E ≥ 1/α_triase (default 10²) | Bukti cukup untuk triase atau moderasi. |
| `ELEVATED` | E ≥ 4 | Sinyal di atas normal yang layak di-review. **Bukan** bukti. |
| `NO_EVIDENCE` | E < 4 | Tidak ditemukan bukti pada tingkat ini. **Bukan** berarti "manusia". |
| `ABSTAINED` | ada alasan abstain | Sistem menolak menilai, dan alasannya dicantumkan. |

Status autentik dari L1 dilaporkan di field terpisah, `authenticity`. Field ini tidak digabung ke band.

### 4.3 Laporan `agd.report/1` (contoh)

```json
{
  "schema_version": "agd.report/1",
  "job_id": "7f0c…",
  "content_sha256": "…",
  "modality": "text",
  "domain": "text:id:academic",
  "band": "ELEVATED",
  "e_value": 6.9,
  "alpha_triage": 0.01,
  "alpha_decision": 0.0001,
  "evidence": [
    {"expert_id": "text-probe", "expert_version": "1.0.0", "domain": "text:id:academic",
     "raw_score": 2.31, "p_value": 0.0049, "e_value": 6.9, "abstained": null,
     "features": {}, "segments": []}
  ],
  "abstain_reasons": [],
  "authenticity": "ABSENT",
  "limitations": ["Single item: decision-grade evidence requires accumulation across units"],
  "disclaimer": "Probabilistic evidence for human review; not proof of origin. AGD never certifies content as human-made without verified provenance.",
  "versions": {"text-probe": "1.0.0", "normalization": "nfkc-zw/2", "calibration:text-probe:text:id:academic": "corpus-id-2026-11"}
}
```

## 5. Matematika fusi (inti breakthrough)

### 5.1 Skor → conformal p-value

Kalibrasi memakai skor expert pada n item manusia yang dibekukan, yaitu h₁…hₙ. Untuk skor baru s:

```
p_marginal(s) = (1 + #{i : hᵢ ≥ s}) / (n + 1)
```

Nilai ini valid secara marginal (super-uniform di bawah null "konten ini dari populasi manusia domain tersebut"). Ini mengikuti hasil conformal klasik: Vovk dkk.; Bates, Candès, Lei, Romano, Sesia (2023), *Testing for outliers with conformal p-values*, Annals of Statistics.

### 5.2 p-value → e-value (kalibrator campuran)

```
e(p) = ∫₀¹ κ·p^(κ−1) dκ = (1 − p + p·ln p) / (p·(ln p)²),   e(1) = 1/2
```

Ini adalah kalibrator p-ke-e yang sah karena ∫₀¹ e(p) dp = 1. Nilai referensinya: e(0.5)=0.6387, e(0.1)=1.2632, e(0.01)=4.4510, e(0.001)=20.7911, e(0.0001)=117.7619.

**Konsekuensi desain yang disengaja:** dengan n kalibrasi, e-value maksimum satu item adalah e(1/(n+1)). Untuk n=1.000 nilainya ≈20,8, dan untuk n=10.000 nilainya ≈117,8. **Satu item dari satu expert tidak akan pernah mencapai `STRONG_AI_EVIDENCE`.** Ini bukan bug. Ini adalah batas Le Cam yang diterjemahkan ke dalam produk: bukti setingkat keputusan *harus* dikumpulkan dari banyak unit, atau datang dari tanda tangan atau watermark.

### 5.3 Mode kondisional (untuk akumulasi)

Saat item-item digabung dengan perkalian, semua conformal p-value memakai set kalibrasi yang sama, sehingga satu sama lain tidak independen. Karena itu ledger memakai p-value yang *valid kondisional terhadap set kalibrasi*, dengan koreksi DKW:

```
p_conditional(s) = min(1, p_marginal(s) + √(ln(1/δ) / (2n)))
```

Dengan probabilitas ≥ 1−δ atas pengambilan set kalibrasi, p ini super-uniform kondisional. Akibatnya, e-value dari unit yang independen di bawah null boleh dikalikan, dan berlaku P(salah tuduh) ≤ α + δ. Default δ = α/10.

### 5.4 Aturan penggabungan di ledger

| Situasi | Aturan | Alasan |
|---|---|---|
| Beberapa expert pada item yang sama | **mean** dari e-value | Expert saling bergantung. Rata-rata e-value selalu valid. |
| Unit anak yang **independen di bawah null** (pemanggil menyatakan `independent=True`, tercatat di laporan) | **produk** dari e-value kondisional | Supermartingale; berlaku ketaksamaan Ville secara anytime. |
| Unit anak yang **tidak** dinyatakan independen (kalimat dalam satu dokumen, dokumen dari penulis yang sama) | **mean** | Aman secara default. |

**Jebakan yang harus diwaspadai:** dokumen-dokumen dari penulis manusia yang sama *tidak* independen di bawah null. Penulis formal secara konsisten mendapat skor tinggi, sehingga mengalikan e-value dari tulisan-tulisannya akan menuduhnya secara palsu. Solusinya adalah **personal baseline**: kalibrasi terhadap tulisan historis terverifikasi milik orang itu, misalnya draf sebelum 2022. Dengan baseline itu, null menjadi "konsisten dengan penulis ini". Ini dikerjakan di Plan 8. Sampai saat itu, akumulasi per penulis memakai mean.

### 5.5 Keputusan

Hipotesis "manusia" ditolak bila E ≥ 1/α. Untuk proses akumulasi yang dipantau terus-menerus, ketaksamaan Ville menjamin P(∃t: Eₜ ≥ 1/α) ≤ α. Karena itu laporan boleh diperbarui setiap kali unit baru masuk tanpa menaikkan tingkat salah tuduh.

## 6. Resep expert per modalitas (target Desember 2026)

| Modalitas | Resep | Dataset evaluasi wajib | Sub-proyek |
|---|---|---|---|
| Teks | Clipped Binoculars + linear probe pada LLM multibahasa 7–8B yang mengerti bahasa Indonesia + mDeBERTa dengan augmentasi humanizer + change-point segmentasi + kelas "AI-refined" | RAID, DetectRL-X, AGD-Bench-ID | Plan 2 |
| Gambar | DINOv3-L beku + readout ReMoT (≈3k parameter); data selaras ala B-Free + generator 2025–26; head per patch | WildAIGC-Bench, AIGI-26, DailyBench | Plan 3 |
| Provenance / watermark | c2pa-rs/python + trust list + OCSP; decoder open dengan cek payload; API vendor; GB 45438; resolver soft-binding | Benchmark soft-binding 2610.04151 | Plan 4 |
| Suara | XLS-R-2B/XEUS + MHFA/AASIST, augmentasi kodek (Opus voice note, telepon), multi-seed | In-the-Wild, ASVspoof 5, set Indonesia | Plan 5 |
| Video / dokumen / musik / kode | VINA + agregasi IV-Bridge + AV-sync; head dokumen berbasis kepadatan teks; fakeprint invarian skala; ModernBERT + agregasi commit | RA-Bench, AIGDoc, AICD | Plan 6 |
| Orkestrator | VLM open-weight memanggil tool, klaim wajib bersitasi, sanitasi teks dalam media | WildAIGC (komplementer B-Free) | Plan 7 |
| Konteks / agen | Ladder Web Bot Auth/TAP/AP2 + telemetri perilaku; atribusi lineage open-set; diversity collapse; personal baseline | FP-Agent, benchmark internal | Plan 8 |

Heuristik lama (ELA, FFT, MFCC, burstiness) **tidak lagi menjadi logika keputusan**. Heuristik itu hanya boleh dipakai sebagai fitur penjelas, atau sebagai expert berstatus `experimental` yang tetap melewati null manusia (Plan 1). Dengan begitu jaminan α tetap berlaku walaupun daya deteksinya rendah.

## 7. Arsitektur deployment

- **Gateway** (FastAPI, stateless): `/v1/analyze/text`, `/v1/analyze/file`, `/v1/health`, `/v1/experts`. Versi API ada di path.
- **Worker GPU** per backbone (LLM, vision, speech) berada di belakang antrean. Job video dan file besar berjalan asinkron (`/v1/jobs`, webhook). Model dimuat saat startup, tidak pernah di dalam request.
- **CalibrationStore**: file JSON `agd.calibration/1` dengan hash konten. File yang rusak akan ditolak dimuat, dan domain yang tidak memiliki file kalibrasi akan abstain.
- **Registry model**: setiap versi expert memiliki laporan evaluasi yang terukur (tidak ada metrik tanpa file eval).
- **Storage**: content-addressed dengan TTL default 24 jam. Data pengguna tidak dipakai untuk training kecuali opt-in.
- **Observability**: latensi per expert, distribusi band, laju abstain, dan drift skor terhadap null.

## 8. Keamanan dan privasi

- Batas upload dibaca secara streaming. CORS memakai allow-list dari environment. Magic-byte sniffing. Verifikasi TLS tidak pernah dimatikan.
- Wajah, suara, dan KTP adalah data pribadi menurut UU PDP No. 27/2022. Prinsipnya minimisasi data, retensi pendek, enkripsi saat disimpan, dan log audit tanpa konten.
- Laporan selalu memuat disclaimer, dan band `STRONG_AI_EVIDENCE` tetap mewajibkan review manusia.

## 9. Gerbang kualitas (berlaku untuk setiap plan)

1. Unit test + CI hijau (ruff + pytest).
2. Expert baru tidak boleh dirilis tanpa laporan harness berisi AUROC, TPR@1%FPR dan @0,1%FPR dengan CI bootstrap 95%, FPR per slice, serta pengecekan leakage (hash set kalibrasi ∩ hash set uji = ∅).
3. Validitas empiris: pada set uji manusia yang di-hold-out, laju `AI_EVIDENCE` ≤ α_triase dalam batas CI.

## 10. Dekomposisi sub-proyek

| Plan | Lingkup | Kriteria keluar |
|---|---|---|
| **1. Fondasi** | Paket `agd`, kontrak data, e-value, kalibrasi, abstain/OOD, ledger, report, ingest, gateway nyata (tanpa skor acak), harness evaluasi, expert heuristik eksperimental, pembersihan klaim | Gateway deterministik; domain tanpa kalibrasi abstain; validitas e-value teruji secara simulasi; CI hijau |
| 2. Expert teks v2 | Normalisasi berversi, Binoculars ter-clip, linear probe, mDeBERTa, segmentasi change-point, porsi mesin | TPR@1%FPR dengan CI pada RAID dan set Indonesia awal |
| 3. Expert gambar v2 | DINOv3 + ReMoT, data selaras, head per patch, evaluasi in-the-wild | Hasil pada WildAIGC-Bench dan AIGI-26 di harness AGD |
| 4. Router provenance/watermark | C2PA + OCSP, CAWG, GB 45438, decoder open + cek payload, API vendor, soft-binding | Skor ternormalisasi dengan tingkat error yang dinyatakan; kasus revokasi gaya Nikon tertangkap |
| 5. Expert suara v2 | ffmpeg, VAD, XLS-R/XEUS + MHFA, augmentasi kodek, lokalisasi | EER multi-seed pada In-the-Wild dan set Indonesia |
| 6. Video, dokumen, musik, kode | Seperti tabel §6 | RA-Bench, AIGDoc, AICD |
| 7. Orkestrator | Pemanggilan tool, penegakan sitasi, sanitasi | Uji: klaim tanpa sitasi selalu dibuang |
| 8. Konteks dan agen | Akumulasi akun/kampanye, personal baseline, ladder agen, atribusi | Laporan red-team berisi biaya evasi |
| 9. AGD-Bench-ID | Korpus manusia Indonesia sebelum 2022 per register, generasi multi-model, studi salah tuduh | FPR per register dipublikasikan |
| 10. Web UI dan SDK | Laporan visual, SDK Python/JS, bot WhatsApp/Telegram, SDK verify-the-real | Uji end-to-end |

## 11. Bukan tujuan (non-goals)

- Menyatakan konten "pasti manusia" tanpa provenance.
- Satu model raksasa end-to-end untuk semua modalitas.
- Menjadi satu-satunya dasar keputusan hukuman terhadap orang.
- Mengutip angka akurasi yang tidak diukur di harness AGD sendiri.
