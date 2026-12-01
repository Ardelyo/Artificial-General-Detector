# AGD 3.0 Plan 1: Fondasi Mesin Bukti — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mengganti gateway berskor acak dengan fondasi "mesin bukti" AGD 3.0 yang deterministik dan teruji. Fondasi ini terdiri dari kontrak data, kalibrasi null-manusia ke e-value, abstain/OOD, evidence ledger, laporan `agd.report/1`, ingest aman, gateway FastAPI, dan harness evaluasi anti-leakage. Satu expert teks heuristik berstatus `experimental` dipakai untuk membuktikan pipeline end-to-end.

**Architecture:** Plan ini membuat paket Python baru `agd/` (monolit in-process untuk tahap ini). Setiap expert menghasilkan `ExpertOutput`. `HumanNullCalibrator` mengubah skor mentah menjadi conformal p-value lalu e-value (kalibrator campuran). `AbstentionPolicy` memutuskan kapan sistem menolak menilai. `EvidenceLedger` menggabungkan e-value (mean atau produk sesuai dependensi). `build_report` memetakan hasilnya ke `Band`. Layanan lama di `modules/` dan skrip di `tools/` dipertahankan sebagai legacy, tetapi tidak lagi dipakai gateway.

**Tech Stack:** Python ≥3.11, FastAPI, Pydantic v2, NumPy, python-multipart, uvicorn; dev: pytest, httpx, ruff; GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-01-agd-3-system-design.md` (wajib dibaca bersama plan ini; §4 kontrak data, §5 matematika fusi).

## Global Constraints

- Python `>=3.11`; nama paket `agd`; versi `3.0.0a0`.
- Arah skor: `raw_score` lebih tinggi = lebih mirip AI, untuk semua expert.
- Formula conformal p: `p = (1 + #{h ≥ s}) / (n + 1)`.
- Kalibrator: `e(p) = (1 − p + p·ln p) / (p·(ln p)²)`, `e(1) = 0.5`.
- Koreksi kondisional: `p_cond = min(1, p + sqrt(ln(1/δ) / (2n)))`.
- Default `alpha_triage = 1e-2`, `alpha_decision = 1e-4`, ambang `ELEVATED = 4.0`, `delta = alpha / 10`.
- `MIN_CALIBRATION_SIZE = 200`. Kalibrasi dengan n < 200 ditolak.
- Abstain teks bila jumlah kata < 150.
- Normalisasi teks: `NORMALIZATION_VERSION = "nfkc-zw/2"`; `normalize_text` idempoten (zero-width dihapus sebelum NFKC, diulang sampai titik tetap).
- Batas upload default `25 * 2**20` byte.
- Skema: laporan `"agd.report/1"`, kalibrasi `"agd.calibration/1"`.
- Disclaimer (salin persis): `"Probabilistic evidence for human review; not proof of origin. AGD never certifies content as human-made without verified provenance."`
- Tidak ada band atau string "human" sebagai vonis di output gateway.
- Tidak ada `random` di jalur analisis. Input yang sama harus menghasilkan output yang sama.
- Kode dan identifier dalam bahasa Inggris. Komentar singkat.

## Review Focus

1. **Teks kosong, spasi saja, atau file 0 byte.** Teks kosong harus menghasilkan `ABSTAINED` dengan alasan `too_short`, dan file 0 byte harus ditolak dengan HTTP 415. Keduanya tidak boleh menghasilkan HTTP 500 (Task 10).
2. **Teks dengan zero-width character atau bentuk Unicode kompatibel** (mis. `ｆｕｌｌｗｉｄｔｈ`, U+200B). Harus menghasilkan `raw_score` yang sama dengan teks bersihnya (Task 9).
3. **File dengan header MIME atau ekstensi palsu** (PNG dikirim sebagai `audio/wav`). Harus dirutekan berdasarkan magic bytes (Task 8, Task 10).
4. **Upload tepat di batas ukuran dan satu byte di atasnya.** Hasilnya masing-masing diterima dan HTTP 413, tanpa memuat seluruh file sekaligus (Task 8, Task 10).
5. **File kalibrasi yang dimodifikasi atau rusak di direktori kalibrasi.** Store harus menolak memuat file itu, gateway tetap hidup dengan status `degraded`, dan domain tersebut abstain (Task 5, Task 10).

---

## File Structure

| File | Tanggung jawab |
|---|---|
| `pyproject.toml` | Paket, dependensi, konfigurasi pytest/ruff |
| `agd/__init__.py` | `__version__ = "3.0.0a0"` |
| `agd/core/evidence.py` | Model Pydantic: `Modality`, `Segment`, `ExpertOutput`, `AbstainReason`, `EvidenceItem`, `Band`, `Report` |
| `agd/core/evalue.py` | Fungsi murni: conformal p, p kondisional, kalibrator p→e, mean/produk, `reject` |
| `agd/core/calibration.py` | `HumanNullCalibrator`, `CalibrationStore`, `CalibrationError`, I/O JSON dengan hash konten |
| `agd/core/abstention.py` | `KnnOOD`, `AbstentionPolicy` |
| `agd/core/ledger.py` | `EvidenceLedger` |
| `agd/core/report.py` | `DISCLAIMER`, `band_for`, `build_report` |
| `agd/ingest/sniff.py` | `sniff_modality` dari magic bytes |
| `agd/ingest/limits.py` | `PayloadTooLarge`, `read_limited` |
| `agd/experts/base.py` | Protocol `Expert` |
| `agd/experts/registry.py` | `ExpertRegistry` |
| `agd/experts/text_normalize.py` | `normalize_text`, `NORMALIZATION_VERSION` |
| `agd/experts/heuristic_text.py` | `HeuristicTextExpert` (port heuristik lama, `experimental`) |
| `agd/gateway/settings.py` | `Settings.from_env()` |
| `agd/gateway/pipeline.py` | `analyze_payload` (orkestrasi in-process) |
| `agd/gateway/app.py` | `create_app` (FastAPI) |
| `agd/eval/manifest.py` | `ManifestItem`, `ManifestError`, `load_manifest` |
| `agd/eval/metrics.py` | `auroc`, `tpr_at_fpr`, `bootstrap_ci` |
| `agd/eval/harness.py` | `LeakageError`, `calibrate_expert`, `evaluate_expert` |
| `agd/eval/__main__.py` | CLI `python -m agd.eval calibrate|run` |
| `core/main.py` | Diganti: `app = create_app()` (menghapus `random`) |
| `Dockerfile`, `docker-compose.yml` | Satu layanan gateway |
| `.github/workflows/ci.yml` | ruff + pytest |
| `tests/agd/...` | Test per modul |
| `legacy/` | `tools/` lama dipindah ke sini, dengan README peringatan |

---

### Task 1: Scaffold paket, CI, dan pembersihan repo

**Files:**
- Create: `pyproject.toml`, `agd/__init__.py`, `agd/core/__init__.py`, `agd/ingest/__init__.py`, `agd/experts/__init__.py`, `agd/gateway/__init__.py`, `agd/eval/__init__.py`, `tests/agd/__init__.py`, `tests/agd/test_package.py`, `.github/workflows/ci.yml`
- Modify: `.gitignore` (tambahkan `~$*`, `.pytest_cache/`, `.ruff_cache/`, `calibrations/*.json` kecuali `calibrations/.gitkeep`)
- Delete: `docs/~$D_Official_Research_Paper.docx`, `tests/results/`, `tests/sota_results.txt`

**Interfaces:**
- Produces: paket `agd` yang bisa di-import; `agd.__version__: str`

- [ ] **Step 1: Write the failing test** di `tests/agd/test_package.py`

```python
import agd

def test_version():
    assert agd.__version__ == "3.0.0a0"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/agd/test_package.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'agd'`)

- [ ] **Step 3: Buat `pyproject.toml` dan `agd/__init__.py`**

`pyproject.toml` berisi:
- `[project]`: `name="agd"`, `version="3.0.0a0"`, `requires-python=">=3.11"`, dependencies `fastapi>=0.110`, `pydantic>=2.6`, `numpy>=1.26`, `python-multipart>=0.0.9`, `uvicorn>=0.27`.
- `[project.optional-dependencies] dev = ["pytest>=8", "httpx>=0.27", "ruff>=0.6"]`.
- `[tool.setuptools.packages.find] include=["agd*"]`.
- `[tool.pytest.ini_options] testpaths=["tests/agd"]`.
- `[build-system] requires=["setuptools>=68"], build-backend="setuptools.build_meta"`.
- `[tool.ruff] line-length=100, target-version="py311"`; `[tool.ruff.lint.per-file-ignores] "tests/**" = ["E401", "E702", "E501"]` (supaya gaya test yang ringkas di plan ini diizinkan).

`ci.yml` menjalankan `pip install -e ".[dev]"`, `ruff check agd tests/agd`, dan `pytest` pada Python 3.11 dan 3.12. Buat juga `calibrations/.gitkeep`.

- [ ] **Step 4: Install the package and run the test**

Run: `pip install -e ".[dev]" && python -m pytest tests/agd/test_package.py -v && ruff check agd tests/agd`
Expected: PASS; ruff `All checks passed!`

- [ ] **Step 5: Hapus file sampah dan commit**

```bash
git rm -q "docs/~\$D_Official_Research_Paper.docx" tests/sota_results.txt
git rm -rq tests/results
git add pyproject.toml agd tests/agd .github .gitignore calibrations/.gitkeep
git commit -m "build: scaffold agd 3.0 package, CI, and repo cleanup"
```

---

### Task 2: Kontrak data (`agd/core/evidence.py`)

**Files:**
- Create: `agd/core/evidence.py`
- Test: `tests/agd/core/test_evidence.py` (+ `tests/agd/core/__init__.py`)

**Interfaces:**
- Produces:
  - `class Modality(str, Enum)`: `TEXT="text"`, `IMAGE="image"`, `AUDIO="audio"`, `VIDEO="video"`, `DOCUMENT="document"`, `UNKNOWN="unknown"`
  - `class Segment(BaseModel)`: `start: float`, `end: float`, `unit: Literal["char","word","sentence","second","frame"]`, `score: float | None = None`. Validator: `start < end`.
  - `class ExpertOutput(BaseModel)`: `expert_id: str`, `expert_version: str`, `raw_score: float` (validator: finite), `n_units: int` (`ge=0`), `segments: list[Segment] = []`, `embedding: list[float] | None = None`, `features: dict[str, float] = {}`
  - `class AbstainReason(str, Enum)`: `TOO_SHORT="too_short"`, `UNCALIBRATED_DOMAIN="uncalibrated_domain"`, `OUT_OF_DISTRIBUTION="out_of_distribution"`, `EXPERT_ERROR="expert_error"`, `UNSUPPORTED_MODALITY="unsupported_modality"`
  - `class EvidenceItem(BaseModel)`: `expert_id: str`, `expert_version: str`, `domain: str`, `raw_score: float | None`, `p_value: float | None`, `e_value: float | None`, `abstained: AbstainReason | None`, `features: dict[str, float] = {}`, `segments: list[Segment] = []`
  - `class Band(str, Enum)`: `STRONG_AI_EVIDENCE`, `AI_EVIDENCE`, `ELEVATED`, `NO_EVIDENCE`, `ABSTAINED` (nilai string = nama member)
  - `class Report(BaseModel)`: `schema_version: Literal["agd.report/1"] = "agd.report/1"`, `job_id: str`, `content_sha256: str`, `modality: Modality`, `domain: str`, `band: Band`, `e_value: float | None`, `alpha_triage: float`, `alpha_decision: float`, `evidence: list[EvidenceItem]`, `abstain_reasons: list[AbstainReason]`, `authenticity: Literal["VERIFIED","INVALID","ABSENT"] = "ABSENT"`, `limitations: list[str]`, `disclaimer: str`, `versions: dict[str, str]`

- [ ] **Step 1: Write the failing tests**

```python
import math, pytest
from pydantic import ValidationError
from agd.core.evidence import ExpertOutput, Segment, Report, Band, Modality

def test_expert_output_rejects_non_finite():
    with pytest.raises(ValidationError):
        ExpertOutput(expert_id="x", expert_version="1", raw_score=math.nan, n_units=1)

def test_segment_requires_start_before_end():
    with pytest.raises(ValidationError):
        Segment(start=5, end=5, unit="word")

def test_report_roundtrip_and_schema():
    r = Report(job_id="j", content_sha256="0"*64, modality=Modality.TEXT, domain="text:en:general",
               band=Band.NO_EVIDENCE, e_value=0.5, alpha_triage=1e-2, alpha_decision=1e-4,
               evidence=[], abstain_reasons=[], limitations=[], disclaimer="d", versions={})
    again = Report.model_validate_json(r.model_dump_json())
    assert again == r and again.schema_version == "agd.report/1" and again.authenticity == "ABSENT"

def test_band_has_no_human_member():
    assert not any("HUMAN" in b.value for b in Band)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/core/test_evidence.py -v`
Expected: FAIL (`ModuleNotFoundError: agd.core.evidence`)

- [ ] **Step 3: Implement the models** sesuai blok Interfaces (Pydantic v2 `field_validator` / `model_validator`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/core/test_evidence.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add agd/core/evidence.py tests/agd/core
git commit -m "feat(core): add evidence data contracts"
```

---

### Task 3: Matematika e-value (`agd/core/evalue.py`)

**Files:**
- Create: `agd/core/evalue.py`
- Test: `tests/agd/core/test_evalue.py`

**Interfaces:**
- Produces:
  - `conformal_p_value(score: float, human_scores_sorted: Sequence[float]) -> float`. Input harus terurut naik; hitung `#{h ≥ s}` dengan `bisect_left`.
  - `conditional_p_value(score: float, human_scores_sorted: Sequence[float], delta: float) -> float`
  - `p_to_e(p: float) -> float`. Raise `ValueError` bila `p ≤ 0` atau `p > 1`.
  - `combine_mean(e_values: Sequence[float]) -> float` dan `combine_product(e_values: Sequence[float]) -> float`. Keduanya raise `ValueError` bila input kosong.
  - `reject(e_value: float, alpha: float) -> bool`, yaitu `e_value >= 1/alpha`.

- [ ] **Step 1: Write the failing tests**

```python
import math, random, pytest
from agd.core.evalue import (conformal_p_value, conditional_p_value, p_to_e,
                             combine_mean, combine_product, reject)

H = sorted(float(i) for i in range(1, 200))  # n = 199

def test_conformal_p_bounds():
    assert conformal_p_value(1e9, H) == pytest.approx(1 / 200)
    assert conformal_p_value(-1e9, H) == 1.0
    assert conformal_p_value(150.0, H) == pytest.approx((1 + 50) / 200)

def test_conditional_p_adds_dkw_margin():
    eps = math.sqrt(math.log(1 / 1e-3) / (2 * 199))
    assert conditional_p_value(1e9, H, 1e-3) == pytest.approx(1 / 200 + eps)
    assert conditional_p_value(-1e9, H, 1e-3) == 1.0

@pytest.mark.parametrize("p,e", [(1.0, 0.5), (0.5, 0.6387), (0.1, 1.2632), (0.01, 4.4510),
                                 (0.001, 20.7911), (0.0001, 117.7619)])
def test_mixture_calibrator_reference_values(p, e):
    assert p_to_e(p) == pytest.approx(e, abs=1e-4)

def test_p_to_e_rejects_invalid():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            p_to_e(bad)

def test_e_value_validity_under_human_null():
    rng = random.Random(0)
    cal = sorted(rng.gauss(0, 1) for _ in range(2000))
    es = [p_to_e(conformal_p_value(rng.gauss(0, 1), cal)) for _ in range(20000)]
    assert sum(es) / len(es) <= 1.02

def test_combiners_and_reject():
    assert combine_mean([2.0, 4.0]) == 3.0
    assert combine_product([2.0, 4.0]) == 8.0
    assert reject(100.0, 1e-2) and not reject(99.9, 1e-2)
    with pytest.raises(ValueError):
        combine_mean([])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/core/test_evalue.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement the five functions** sesuai rumus di Global Constraints. `p_to_e(1.0)` mengembalikan `0.5` secara eksplisit (limit).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/core/test_evalue.py -v`
Expected: 11 passed

- [ ] **Step 5: Commit**

```bash
git add agd/core/evalue.py tests/agd/core/test_evalue.py
git commit -m "feat(core): add conformal p-values and mixture e-value calibrator"
```

---

### Task 4: Abstain dan OOD (`agd/core/abstention.py`)

**Files:**
- Create: `agd/core/abstention.py`
- Test: `tests/agd/core/test_abstention.py`

**Interfaces:**
- Consumes: `Modality`, `ExpertOutput`, `AbstainReason` (Task 2); `HumanNullCalibrator` (Task 5; hanya atribut `.ood`, di-import di bawah `TYPE_CHECKING` agar tidak terjadi import sirkular)
- Produces:
  - `class KnnOOD`:
    - `@classmethod fit(cls, reference: Sequence[Sequence[float]], k: int = 10, quantile: float = 0.99, max_reference: int = 2000) -> KnnOOD`. Simpan maksimal 2000 baris pertama. `threshold` = kuantil `quantile` dari jarak leave-one-out ke tetangga ke-k.
    - `distance(self, x: Sequence[float]) -> float` adalah jarak Euclid ke tetangga ke-k.
    - `is_ood(self, x) -> bool`, yaitu `distance > threshold`.
    - `to_dict() -> dict` dan `@classmethod from_dict(d) -> KnnOOD`.
  - `class AbstentionPolicy(min_units: Mapping[Modality, int] | None = None)`, dengan default `{Modality.TEXT: 150}` dan modalitas lain `1`.
    - `check(self, modality: Modality, output: ExpertOutput, calibrator: HumanNullCalibrator | None) -> AbstainReason | None`. Urutan cek: `calibrator is None` → `UNCALIBRATED_DOMAIN`; `n_units < min` → `TOO_SHORT`; `calibrator.ood` ada, embedding ada, dan OOD → `OUT_OF_DISTRIBUTION`; selain itu `None`.

- [ ] **Step 1: Write the failing tests**

```python
import random
from types import SimpleNamespace
from agd.core.abstention import KnnOOD, AbstentionPolicy
from agd.core.evidence import ExpertOutput, Modality, AbstainReason

def out(n_units, emb=None):
    return ExpertOutput(expert_id="x", expert_version="1", raw_score=0.1, n_units=n_units, embedding=emb)

def test_knn_ood_flags_far_points_and_roundtrips():
    rng = random.Random(0)
    ref = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(500)]
    ood = KnnOOD.fit(ref, k=10)
    assert not ood.is_ood([0.0, 0.0]) and ood.is_ood([50.0, 50.0])
    assert KnnOOD.from_dict(ood.to_dict()).threshold == ood.threshold

def test_policy_order():
    pol = AbstentionPolicy()
    assert pol.check(Modality.TEXT, out(500), None) == AbstainReason.UNCALIBRATED_DOMAIN
    cal = SimpleNamespace(ood=None)
    assert pol.check(Modality.TEXT, out(149), cal) == AbstainReason.TOO_SHORT
    assert pol.check(Modality.TEXT, out(150), cal) is None
    rng = random.Random(1)
    cal_ood = SimpleNamespace(ood=KnnOOD.fit([[rng.gauss(0, 1)] for _ in range(300)]))
    assert pol.check(Modality.TEXT, out(500, [99.0]), cal_ood) == AbstainReason.OUT_OF_DISTRIBUTION
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/core/test_abstention.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `KnnOOD` (NumPy pairwise distance) and `AbstentionPolicy`.**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/core/test_abstention.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add agd/core/abstention.py tests/agd/core/test_abstention.py
git commit -m "feat(core): add kNN OOD detector and abstention policy"
```

---

### Task 5: Kalibrator null-manusia dan store (`agd/core/calibration.py`)

**Files:**
- Create: `agd/core/calibration.py`
- Test: `tests/agd/core/test_calibration.py`

**Interfaces:**
- Consumes: `conformal_p_value`, `conditional_p_value`, `p_to_e` (Task 3); `ExpertOutput` (Task 2); `KnnOOD` (Task 4), sebagai field opsional
- Produces:
  - `class CalibrationError(Exception)`; `MIN_CALIBRATION_SIZE = 200`
  - `@dataclass(frozen=True) class HumanNullCalibrator` dengan field: `expert_id: str`, `expert_version: str`, `domain: str`, `corpus_id: str`, `frozen_at: str` (ISO date), `scores: tuple[float, ...]` (terurut naik), `item_sha256: frozenset[str]`, `ood: KnnOOD | None = None`
    - `@classmethod fit(cls, scores, *, expert_id, expert_version, domain, corpus_id, frozen_at, item_sha256, embeddings=None) -> HumanNullCalibrator`. Raise `CalibrationError` bila `len(scores) < 200`, ada nilai non-finite, atau `len(item_sha256) != len(scores)`. Bila `embeddings` diberikan, fit `KnnOOD`.
    - `evaluate(self, raw_score: float, mode: Literal["marginal","conditional"] = "marginal", delta: float = 1e-3) -> tuple[float, float]` mengembalikan `(p, e)`.
    - `save(self, path: Path) -> None` dan `@classmethod load(cls, path: Path) -> HumanNullCalibrator`. Format JSON: `{"schema": "agd.calibration/1", ...field..., "content_sha256": <sha256 dari JSON kanonik semua field lain, sort_keys=True, separators=(",",":")>}`. `load` me-raise `CalibrationError` bila skema salah atau hash tidak cocok.
  - `class CalibrationStore(directory: Path)`:
    - `load_all() -> list[str]` memuat semua `*.json` dan mengembalikan daftar nama file yang ditolak.
    - `get(expert_id: str, domain: str) -> HumanNullCalibrator | None`
    - `__len__`
    - Nama file: `f"{expert_id}__{domain.replace(':', '-')}.json"`.

- [ ] **Step 1: Write the failing tests**

```python
import json, pytest
from agd.core.calibration import HumanNullCalibrator, CalibrationStore, CalibrationError

def make(n=300):
    scores = [i / n for i in range(n)]
    return HumanNullCalibrator.fit(scores, expert_id="heuristic-text", expert_version="0.1.0",
        domain="text:en:general", corpus_id="unit", frozen_at="2026-12-01",
        item_sha256={f"{i:064x}" for i in range(n)})

def test_fit_rejects_small_corpus():
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.fit([0.1] * 199, expert_id="x", expert_version="1", domain="d",
            corpus_id="c", frozen_at="2026-12-01", item_sha256={f"{i}" for i in range(199)})

def test_evaluate_marginal_and_conditional():
    cal = make()
    p, e = cal.evaluate(10.0)
    assert p == pytest.approx(1 / 301) and e > 6.9
    pc, ec = cal.evaluate(10.0, mode="conditional", delta=1e-3)
    assert pc > p and ec < e

def test_save_load_roundtrip_and_tamper_detection(tmp_path):
    cal = make(); f = tmp_path / "heuristic-text__text-en-general.json"
    cal.save(f)
    assert HumanNullCalibrator.load(f) == cal
    data = json.loads(f.read_text()); data["scores"][0] = -5.0; f.write_text(json.dumps(data))
    with pytest.raises(CalibrationError):
        HumanNullCalibrator.load(f)

def test_store_skips_tampered_and_finds_valid(tmp_path):
    make().save(tmp_path / "heuristic-text__text-en-general.json")
    (tmp_path / "broken__x.json").write_text("{not json")
    store = CalibrationStore(tmp_path)
    assert store.load_all() == ["broken__x.json"]
    assert store.get("heuristic-text", "text:en:general") is not None
    assert store.get("heuristic-text", "text:id:formal") is None and len(store) == 1
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/core/test_calibration.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `HumanNullCalibrator` and `CalibrationStore`** sesuai Interfaces. `item_sha256` diserialisasi sebagai list terurut.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/core/test_calibration.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add agd/core/calibration.py tests/agd/core/test_calibration.py
git commit -m "feat(core): add human-null calibrator with integrity-checked store"
```

---

### Task 6: Evidence ledger (`agd/core/ledger.py`)

**Files:**
- Create: `agd/core/ledger.py`
- Test: `tests/agd/core/test_ledger.py`

**Interfaces:**
- Consumes: `EvidenceItem` (Task 2); `combine_mean`, `combine_product` (Task 3)
- Produces: `class EvidenceLedger` dengan method:
  - `add_item(unit_id: str, item: EvidenceItem) -> None`
  - `add_child(parent_id: str, child_id: str, independent: bool) -> None`. Raise `ValueError` bila sebuah unit diberi item sekaligus anak, atau bila terbentuk siklus.
  - `unit_e_value(unit_id: str) -> float | None`. Unit dengan item mengembalikan `combine_mean` dari e-value item yang tidak abstain. Unit dengan anak menggabungkan e-value anak yang bukan `None`: produk bila **semua** edge anak `independent=True`, selain itu mean. Bila tidak ada nilai, kembalikan `None`.
  - `independence_assumptions(unit_id: str) -> list[tuple[str, str]]` mengembalikan edge independen di subtree, untuk dicatat di laporan.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from agd.core.ledger import EvidenceLedger
from agd.core.evidence import EvidenceItem, AbstainReason

def item(e, abstained=None):
    return EvidenceItem(expert_id="x", expert_version="1", domain="d", raw_score=0.0,
                        p_value=None, e_value=e, abstained=abstained)

def test_items_are_averaged_and_abstained_ignored():
    led = EvidenceLedger()
    led.add_item("doc", item(2.0)); led.add_item("doc", item(6.0))
    led.add_item("doc", item(None, AbstainReason.TOO_SHORT))
    assert led.unit_e_value("doc") == 4.0

def test_independent_children_multiply_dependent_average():
    led = EvidenceLedger()
    for i, e in enumerate([3.0, 5.0]):
        led.add_item(f"d{i}", item(e)); led.add_child("campaign", f"d{i}", independent=True)
    assert led.unit_e_value("campaign") == 15.0
    assert led.independence_assumptions("campaign") == [("campaign", "d0"), ("campaign", "d1")]
    led2 = EvidenceLedger()
    for i, e in enumerate([3.0, 5.0]):
        led2.add_item(f"s{i}", item(e)); led2.add_child("doc", f"s{i}", independent=False)
    assert led2.unit_e_value("doc") == 4.0

def test_all_abstained_unit_is_none_and_mixing_is_rejected():
    led = EvidenceLedger()
    led.add_item("u", item(None, AbstainReason.TOO_SHORT))
    assert led.unit_e_value("u") is None
    with pytest.raises(ValueError):
        led.add_child("u", "v", independent=True)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/core/test_ledger.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `EvidenceLedger`** (dict item per unit, dict edge `parent → [(child, independent)]`, evaluasi rekursif).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/core/test_ledger.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add agd/core/ledger.py tests/agd/core/test_ledger.py
git commit -m "feat(core): add evidence ledger with dependence-aware combination"
```

---

### Task 7: Band dan pembangun laporan (`agd/core/report.py`)

**Files:**
- Create: `agd/core/report.py`
- Test: `tests/agd/core/test_report.py`

**Interfaces:**
- Consumes: `Band`, `Report`, `EvidenceItem`, `AbstainReason`, `Modality` (Task 2)
- Produces:
  - `DISCLAIMER: str` (salin persis dari Global Constraints)
  - `ELEVATED_THRESHOLD = 4.0`
  - `SINGLE_ITEM_LIMITATION = "Single item: decision-grade evidence requires accumulation across units"`
  - `band_for(e_value: float | None, alpha_triage: float, alpha_decision: float) -> Band`
  - `build_report(*, job_id: str, content_sha256: str, modality: Modality, domain: str, evidence: list[EvidenceItem], e_value: float | None, abstain_reasons: list[AbstainReason], versions: dict[str, str], alpha_triage: float = 1e-2, alpha_decision: float = 1e-4, limitations: list[str] | None = None) -> Report`. Band = `ABSTAINED` bila `e_value is None`. Bila `e_value` ada, `SINGLE_ITEM_LIMITATION` ditambahkan ke `limitations`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from agd.core.report import band_for, build_report, DISCLAIMER, SINGLE_ITEM_LIMITATION
from agd.core.evidence import Band, Modality, AbstainReason

@pytest.mark.parametrize("e,band", [(None, Band.ABSTAINED), (0.5, Band.NO_EVIDENCE),
    (3.99, Band.NO_EVIDENCE), (4.0, Band.ELEVATED), (100.0, Band.AI_EVIDENCE),
    (9999.0, Band.AI_EVIDENCE), (10000.0, Band.STRONG_AI_EVIDENCE)])
def test_band_thresholds(e, band):
    assert band_for(e, 1e-2, 1e-4) == band

def test_build_report_abstained_and_disclaimer():
    r = build_report(job_id="j", content_sha256="0"*64, modality=Modality.TEXT,
                     domain="text:id:formal", evidence=[], e_value=None,
                     abstain_reasons=[AbstainReason.UNCALIBRATED_DOMAIN], versions={})
    assert r.band == Band.ABSTAINED and r.disclaimer == DISCLAIMER
    assert DISCLAIMER == ("Probabilistic evidence for human review; not proof of origin. "
                          "AGD never certifies content as human-made without verified provenance.")

def test_build_report_adds_single_item_limitation():
    r = build_report(job_id="j", content_sha256="0"*64, modality=Modality.TEXT, domain="d",
                     evidence=[], e_value=6.9, abstain_reasons=[], versions={})
    assert r.band == Band.ELEVATED and SINGLE_ITEM_LIMITATION in r.limitations
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/core/test_report.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `band_for` and `build_report`.**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/core/test_report.py -v`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add agd/core/report.py tests/agd/core/test_report.py
git commit -m "feat(core): add verdict bands and report builder"
```

---

### Task 8: Ingest aman (`agd/ingest/`)

**Files:**
- Create: `agd/ingest/sniff.py`, `agd/ingest/limits.py`
- Test: `tests/agd/ingest/test_sniff.py`, `tests/agd/ingest/test_limits.py` (+ `__init__.py`)

**Interfaces:**
- Consumes: `Modality` (Task 2)
- Produces:
  - `sniff_modality(head: bytes) -> Modality`. Signature yang dikenali:
    - PNG `\x89PNG\r\n\x1a\n`, JPEG `\xff\xd8\xff`, GIF `GIF87a`/`GIF89a`, WebP `RIFF????WEBP` → IMAGE
    - WAV `RIFF????WAVE`, MP3 `ID3` atau `\xff\xfb`/`\xff\xf3`/`\xff\xf2`, OGG `OggS`, FLAC `fLaC` → AUDIO
    - MP4/MOV `????ftyp` (offset 4), WebM/MKV `\x1a\x45\xdf\xa3` → VIDEO
    - PDF `%PDF-` → DOCUMENT
    - selain itu UNKNOWN
  - `class PayloadTooLarge(Exception)`
  - `async def read_limited(upload: UploadFile, max_bytes: int, chunk_size: int = 1 << 16) -> bytes`. Baca per chunk. Raise `PayloadTooLarge` segera setelah total melebihi `max_bytes`.

- [ ] **Step 1: Write the failing tests**

```python
# test_sniff.py
import pytest
from agd.ingest.sniff import sniff_modality
from agd.core.evidence import Modality

@pytest.mark.parametrize("head,mod", [
    (b"\x89PNG\r\n\x1a\n" + b"0"*8, Modality.IMAGE), (b"\xff\xd8\xff\xe0", Modality.IMAGE),
    (b"RIFF\x00\x00\x00\x00WEBPVP8 ", Modality.IMAGE), (b"GIF89a", Modality.IMAGE),
    (b"RIFF\x00\x00\x00\x00WAVEfmt ", Modality.AUDIO), (b"ID3\x03", Modality.AUDIO),
    (b"OggS\x00", Modality.AUDIO), (b"fLaC", Modality.AUDIO),
    (b"\x00\x00\x00\x18ftypmp42", Modality.VIDEO), (b"\x1a\x45\xdf\xa3", Modality.VIDEO),
    (b"%PDF-1.7", Modality.DOCUMENT), (b"", Modality.UNKNOWN), (b"hello", Modality.UNKNOWN)])
def test_sniff(head, mod):
    assert sniff_modality(head) == mod
```

```python
# test_limits.py
import asyncio, io, pytest
from starlette.datastructures import UploadFile
from agd.ingest.limits import read_limited, PayloadTooLarge

def up(n): return UploadFile(file=io.BytesIO(b"x" * n), filename="f")

def test_exact_limit_ok():
    assert len(asyncio.run(read_limited(up(1000), 1000, chunk_size=64))) == 1000

def test_one_over_limit_rejected():
    with pytest.raises(PayloadTooLarge):
        asyncio.run(read_limited(up(1001), 1000, chunk_size=64))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/ingest -v`
Expected: FAIL

- [ ] **Step 3: Implement `sniff_modality` (urutan cek: RIFF dibedakan oleh byte 8–12) and `read_limited`.**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/ingest -v`
Expected: 15 passed

- [ ] **Step 5: Commit**

```bash
git add agd/ingest tests/agd/ingest
git commit -m "feat(ingest): add magic-byte sniffing and streaming size limits"
```

---

### Task 9: Kontrak expert, registry, dan expert teks heuristik

**Files:**
- Create: `agd/experts/base.py`, `agd/experts/registry.py`, `agd/experts/text_normalize.py`, `agd/experts/heuristic_text.py`
- Test: `tests/agd/experts/test_registry.py`, `tests/agd/experts/test_heuristic_text.py` (+ `__init__.py`)

**Interfaces:**
- Consumes: `Modality`, `ExpertOutput` (Task 2)
- Produces:
  - `class Expert(Protocol)`: atribut `expert_id: str`, `version: str`, `modality: Modality`, `status: Literal["experimental", "validated"]`; method `analyze(self, payload: bytes | str) -> ExpertOutput`
  - `class ExpertRegistry`:
    - `register(expert: Expert) -> None`. Raise `ValueError` bila `expert_id` duplikat.
    - `get(expert_id: str) -> Expert`
    - `for_modality(m: Modality) -> list[Expert]`
    - `info() -> list[dict]` dengan key `expert_id`, `version`, `modality`, `status`
  - `NORMALIZATION_VERSION = "nfkc-zw/2"`; `normalize_text(text: str) -> str` menghapus U+200B, U+200C, U+200D, U+2060, dan U+FEFF SEBELUM (dan sesudah) NFKC, lalu mengganti runtutan whitespace dengan satu spasi dan `strip`, diulang sampai titik tetap sehingga idempoten (`normalize_text(normalize_text(s)) == normalize_text(s)`).
  - `class HeuristicTextExpert` dengan `expert_id="heuristic-text"`, `version="0.1.0"`, `modality=Modality.TEXT`, `status="experimental"`.
    - `analyze(payload)` menormalisasi teks lalu menghitung empat fitur. Fungsi `compute_burstiness`, `compute_entropy`, `compute_ngram_repetition(n=2)`, dan `compute_perplexity_proxy` dipindahkan dari `modules/agd-text/main.py:48-75` ke file ini; logikanya disalin apa adanya.
    - Skor fitur sama seperti `modules/agd-text/main.py:118-120`: `cv_score = max(0, 1 − cv/0.6)`, `entropy_score = max(0, 1 − entropy/9)`, `ngram_score = clip(ngram_rep·2.5, 0, 1)`, `perp_proxy`.
    - `raw_score = 0.30·cv_score + 0.30·entropy_score + 0.25·ngram_score + 0.15·perp_proxy`.
    - `n_units` = jumlah kata hasil normalisasi.
    - `embedding = [cv, entropy, ngram_rep, perp_proxy]` (nilai mentah).
    - `features` berisi keempat skor fitur.
    - Payload `bytes` di-decode UTF-8 dengan `errors="replace"`.

- [ ] **Step 1: Write the failing tests**

```python
# test_heuristic_text.py
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.experts.text_normalize import normalize_text

TXT = ("The committee reviewed the proposal carefully. It found several gaps in the budget. "
       "Members asked for revised numbers by Friday. Nobody expected the delay to last a month.") * 3

def test_deterministic_and_bounded():
    ex = HeuristicTextExpert()
    a, b = ex.analyze(TXT), ex.analyze(TXT)
    assert a == b and 0.0 <= a.raw_score <= 1.0 and a.n_units == len(TXT.split())

def test_normalization_invariance():
    dirty = TXT.replace("The", "Ｔｈｅ").replace(" ", " ​", 5)
    ex = HeuristicTextExpert()
    assert normalize_text(dirty) == normalize_text(TXT)
    assert ex.analyze(dirty).raw_score == ex.analyze(TXT).raw_score

def test_empty_text_has_zero_units():
    assert HeuristicTextExpert().analyze("   ​ ").n_units == 0
```

```python
# test_registry.py
import pytest
from agd.experts.registry import ExpertRegistry
from agd.experts.heuristic_text import HeuristicTextExpert
from agd.core.evidence import Modality

def test_registry():
    reg = ExpertRegistry(); reg.register(HeuristicTextExpert())
    assert [e.expert_id for e in reg.for_modality(Modality.TEXT)] == ["heuristic-text"]
    assert reg.for_modality(Modality.IMAGE) == []
    assert reg.info()[0]["status"] == "experimental"
    with pytest.raises(ValueError):
        reg.register(HeuristicTextExpert())
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/experts -v`
Expected: FAIL

- [ ] **Step 3: Implement the four files** sesuai Interfaces. Teks kosong menghasilkan `raw_score = 0.0`, `n_units = 0`, dan semua fitur `0.0` (fungsi lama mengembalikan default untuk input pendek; pertahankan itu dan pastikan tidak ada pembagian dengan nol).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/experts -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add agd/experts tests/agd/experts
git commit -m "feat(experts): add expert protocol, registry, and experimental heuristic text expert"
```

---

### Task 10: Pipeline dan gateway FastAPI (menghapus skor acak)

**Files:**
- Create: `agd/gateway/settings.py`, `agd/gateway/pipeline.py`, `agd/gateway/app.py`, `Dockerfile`
- Modify: `core/main.py` (ganti seluruh isi), `docker-compose.yml` (ganti seluruh isi)
- Test: `tests/agd/gateway/test_pipeline.py`, `tests/agd/gateway/test_app.py` (+ `__init__.py`)

**Interfaces:**
- Consumes: semua produk Task 2–9
- Produces:
  - `class Settings(BaseModel)`:
    - Field: `max_upload_bytes: int = 25 * 2**20`, `cors_origins: list[str] = []`, `calibration_dir: Path = Path("calibrations")`, `alpha_triage: float = 1e-2`, `alpha_decision: float = 1e-4`.
    - `@classmethod from_env(cls) -> Settings` membaca `AGD_MAX_UPLOAD_BYTES`, `AGD_CORS_ORIGINS` (dipisah koma), `AGD_CALIBRATION_DIR`, `AGD_ALPHA_TRIAGE`, dan `AGD_ALPHA_DECISION`.
  - `def analyze_payload(payload: bytes | str, *, modality: Modality, domain: str, registry: ExpertRegistry, store: CalibrationStore, settings: Settings, policy: AbstentionPolicy | None = None) -> Report`:
    - Bila `content_sha256` = sha256 dari payload; untuk teks, dari UTF-8 hasil `normalize_text`.
    - Bila modality tidak punya expert → abstain `UNSUPPORTED_MODALITY`.
    - Untuk setiap expert: jalankan `analyze`. Exception menghasilkan item abstain `EXPERT_ERROR`, tanpa raise. Lalu `policy.check`. Bila lolos, `calibrator.evaluate(raw, "marginal")`.
    - Item dimasukkan ke `EvidenceLedger` dengan unit id = `content_sha256`, lalu `build_report`.
    - `job_id = content_sha256[:16]` + `"-"` + nama domain, sehingga deterministik.
    - `versions` berisi id→versi setiap expert, `normalization`→`NORMALIZATION_VERSION`, dan `calibration:<expert>:<domain>`→`corpus_id`.
  - `def create_app(settings: Settings | None = None, registry: ExpertRegistry | None = None, store: CalibrationStore | None = None) -> FastAPI`. Defaultnya `Settings.from_env()`, registry berisi `HeuristicTextExpert`, dan store dari `settings.calibration_dir` (memanggil `load_all()`, file yang ditolak dicatat di `app.state.rejected_calibrations`). Endpoint:
    - `GET /v1/health` → `{"status": "ok" | "degraded", "experts": int, "calibrations": int, "rejected_calibrations": list[str]}`. Status `degraded` bila `calibrations == 0` atau ada file yang ditolak.
    - `GET /v1/experts` → `registry.info()`
    - `POST /v1/analyze/text`, body JSON `{"text": str, "domain": str = "text:en:general"}` → `Report`
    - `POST /v1/analyze/file`, multipart `file` + form `domain` (default `"<modality>:en:general"`) → `Report`. Modality dari `sniff_modality(payload[:64])`. Respons 413 bila `PayloadTooLarge`, 415 bila `UNKNOWN`.
    - CORS hanya bila `settings.cors_origins` tidak kosong, dengan `allow_credentials=False`.
  - `core/main.py`: `from agd.gateway.app import create_app` lalu `app = create_app()`. File ini tidak lagi mengandung `import random`.
  - `Dockerfile`: `python:3.12-slim`, `COPY . /app`, `WORKDIR /app`, `pip install .`, `CMD ["uvicorn", "core.main:app", "--host", "0.0.0.0", "--port", "8000"]`.
  - `docker-compose.yml`: satu service `gateway` (build `.`, port `8000:8000`, volume `./calibrations:/app/calibrations:ro`).

- [ ] **Step 1: Write the failing tests**

```python
# test_app.py
import random
from fastapi.testclient import TestClient
from agd.gateway.app import create_app
from agd.gateway.settings import Settings
from agd.core.calibration import HumanNullCalibrator
from agd.experts.heuristic_text import HeuristicTextExpert

LONG = " ".join(f"word{i % 97} appears here in sentence {i}." for i in range(60))

def calibrated_dir(tmp_path):
    rng = random.Random(0); ex = HeuristicTextExpert()
    scores = [ex.analyze(" ".join(f"w{rng.randint(0, 400)}" for _ in range(200))).raw_score
              for _ in range(250)]
    HumanNullCalibrator.fit(scores, expert_id="heuristic-text", expert_version="0.1.0",
        domain="text:en:general", corpus_id="unit-human", frozen_at="2026-12-01",
        item_sha256={f"{i:064x}" for i in range(250)}).save(
        tmp_path / "heuristic-text__text-en-general.json")
    return tmp_path

def client(tmp_path, **kw):
    return TestClient(create_app(Settings(calibration_dir=tmp_path, **kw)))

def test_deterministic_no_random(tmp_path):
    c = client(calibrated_dir(tmp_path))
    a = c.post("/v1/analyze/text", json={"text": LONG}).json()
    b = c.post("/v1/analyze/text", json={"text": LONG}).json()
    assert a == b and a["schema_version"] == "agd.report/1" and a["band"] != "ABSTAINED"
    assert "human" not in a["band"].lower()

def test_uncalibrated_domain_abstains(tmp_path):
    r = client(calibrated_dir(tmp_path)).post(
        "/v1/analyze/text", json={"text": LONG, "domain": "text:id:formal"}).json()
    assert r["band"] == "ABSTAINED" and r["abstain_reasons"] == ["uncalibrated_domain"]

def test_empty_text_abstains_not_500(tmp_path):
    r = client(calibrated_dir(tmp_path)).post("/v1/analyze/text", json={"text": "  ​ "})
    assert r.status_code == 200 and r.json()["abstain_reasons"] == ["too_short"]

def test_upload_limits_and_type_routing(tmp_path):
    c = client(calibrated_dir(tmp_path), max_upload_bytes=1000)
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 992  # exactly 1000 bytes, mislabelled as audio
    ok = c.post("/v1/analyze/file", files={"file": ("a.wav", png, "audio/wav")})
    assert ok.status_code == 200 and ok.json()["modality"] == "image"
    assert ok.json()["abstain_reasons"] == ["unsupported_modality"]
    big = c.post("/v1/analyze/file", files={"file": ("a.png", png + b"0", "image/png")})
    assert big.status_code == 413
    assert c.post("/v1/analyze/file", files={"file": ("x.bin", b"hello", "image/png")}).status_code == 415
    assert c.post("/v1/analyze/file", files={"file": ("e.png", b"", "image/png")}).status_code == 415

def test_health_degraded_on_tampered_calibration(tmp_path):
    d = calibrated_dir(tmp_path); (d / "bad__x.json").write_text("{")
    h = client(d).get("/v1/health").json()
    assert h["status"] == "degraded" and h["rejected_calibrations"] == ["bad__x.json"]
    assert h["calibrations"] == 1

def test_core_main_has_no_random():
    src = open("core/main.py", encoding="utf-8").read()
    assert "random" not in src and "create_app" in src
```

`test_pipeline.py` menguji `analyze_payload` secara langsung dengan expert palsu yang me-raise exception, untuk memastikan hasilnya item `expert_error` dan band `ABSTAINED`:

```python
from agd.gateway.pipeline import analyze_payload
from agd.gateway.settings import Settings
from agd.experts.registry import ExpertRegistry
from agd.core.calibration import CalibrationStore
from agd.core.evidence import Modality

class Boom:
    expert_id, version, modality, status = "boom", "0", Modality.TEXT, "experimental"
    def analyze(self, payload): raise RuntimeError("model failed")

def test_expert_error_is_contained(tmp_path):
    reg = ExpertRegistry(); reg.register(Boom())
    r = analyze_payload("text " * 200, modality=Modality.TEXT, domain="text:en:general",
                        registry=reg, store=CalibrationStore(tmp_path), settings=Settings())
    assert r.band.value == "ABSTAINED" and r.evidence[0].abstained.value == "expert_error"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/gateway -v`
Expected: FAIL

- [ ] **Step 3: Implement `settings.py`, `pipeline.py`, `app.py`; replace `core/main.py`, `docker-compose.yml`; add `Dockerfile`.**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/gateway -v && python -m pytest`
Expected: semua test lulus (gateway: 7 passed)

- [ ] **Step 5: Commit**

```bash
git add agd/gateway core/main.py Dockerfile docker-compose.yml tests/agd/gateway
git commit -m "feat(gateway): replace random-score orchestrator with calibrated evidence pipeline"
```

---

### Task 11: Harness evaluasi dan CLI kalibrasi (`agd/eval/`)

**Files:**
- Create: `agd/eval/manifest.py`, `agd/eval/metrics.py`, `agd/eval/harness.py`, `agd/eval/__main__.py`
- Test: `tests/agd/eval/test_metrics.py`, `tests/agd/eval/test_manifest.py`, `tests/agd/eval/test_harness.py` (+ `__init__.py`)

**Interfaces:**
- Consumes: `HumanNullCalibrator` (Task 5), `ExpertRegistry`/`Expert` (Task 9), `reject` (Task 3)
- Produces:
  - `@dataclass(frozen=True) class ManifestItem`: `id: str`, `sha256: str`, `label: Literal["human", "ai"]`, `domain: str`, `source: str`, `text: str | None`, `path: Path | None`. Tepat satu dari `text` atau `path` terisi.
  - `class ManifestError(Exception)`
  - `load_manifest(path: Path, verify: bool = True) -> list[ManifestItem]`. Format JSONL; `path` relatif terhadap direktori manifest. Raise `ManifestError` bila: file hilang, sha256 tidak cocok (dihitung dari bytes file, atau dari UTF-8 `text`), label tidak valid, id duplikat, atau manifest kosong. **Tidak ada fallback.**
  - `auroc(labels: Sequence[int], scores: Sequence[float]) -> float` (Mann–Whitney, ties = 0.5)
  - `tpr_at_fpr(labels, scores, fpr: float) -> float`. Ambang = kuantil `(1 − fpr)` dari skor negatif (label 0). TPR = proporsi positif dengan skor > ambang.
  - `bootstrap_ci(metric: Callable[[Sequence[int], Sequence[float]], float], labels, scores, n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]`. Resampling dilakukan terstratifikasi per kelas, sehingga setiap resample memuat kedua kelas. Interval dihitung dengan metode persentil.
  - `class LeakageError(Exception)`
  - `calibrate_expert(expert: Expert, items: list[ManifestItem], *, domain: str, corpus_id: str, frozen_at: str) -> HumanNullCalibrator`. Hanya memakai item `label == "human"` dengan domain yang cocok; raise `ManifestError` bila ada item AI dalam manifest kalibrasi.
  - `evaluate_expert(expert: Expert, items: list[ManifestItem], calibrator: HumanNullCalibrator, alpha_triage: float = 1e-2) -> dict`. Raise `LeakageError` bila `{i.sha256} ∩ calibrator.item_sha256 ≠ ∅`. Mengembalikan `{"n", "n_human", "n_ai", "auroc", "auroc_ci", "tpr_at_1pct_fpr", "tpr_at_1pct_fpr_ci", "tpr_at_0_1pct_fpr", "human_flag_rate_at_alpha_triage", "expert_id", "expert_version", "calibration_corpus"}`.
  - CLI:
    - `python -m agd.eval calibrate --expert heuristic-text --manifest M --domain D --corpus-id C --frozen-at YYYY-MM-DD --out calibrations/`
    - `python -m agd.eval run --expert heuristic-text --manifest M --calibration F --out report.json`
    - Exit code bukan 0 bila terjadi `ManifestError` atau `LeakageError`, dengan pesan error ke stderr.

- [ ] **Step 1: Write the failing tests**

```python
# test_metrics.py
import pytest
from agd.eval.metrics import auroc, tpr_at_fpr, bootstrap_ci

def test_auroc_known_values():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5

def test_tpr_at_fpr():
    labels = [0] * 100 + [1] * 10
    scores = [i / 100 for i in range(100)] + [0.995] * 5 + [0.5] * 5
    assert tpr_at_fpr(labels, scores, 0.01) == 0.5

def test_bootstrap_ci_contains_point():
    labels = [0] * 50 + [1] * 50; scores = [i / 100 for i in range(100)]
    lo, hi = bootstrap_ci(auroc, labels, scores, n_boot=200)
    assert lo <= auroc(labels, scores) <= hi
```

```python
# test_manifest.py
import hashlib, json, pytest
from agd.eval.manifest import load_manifest, ManifestError

def write(tmp_path, rows):
    p = tmp_path / "m.jsonl"; p.write_text("\n".join(json.dumps(r) for r in rows)); return p

def row(i, text, label="human", sha=None):
    return {"id": str(i), "text": text, "label": label, "domain": "text:en:general",
            "source": "unit", "sha256": sha or hashlib.sha256(text.encode()).hexdigest()}

def test_loads_valid(tmp_path):
    assert len(load_manifest(write(tmp_path, [row(1, "a"), row(2, "b", "ai")]))) == 2

@pytest.mark.parametrize("rows", [[], [row(1, "a", sha="0" * 64)], [row(1, "a"), row(1, "b")],
                                  [row(1, "a", label="maybe")]])
def test_fails_loudly(tmp_path, rows):
    with pytest.raises(ManifestError):
        load_manifest(write(tmp_path, rows))

def test_missing_file_fails(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps({"id": "1", "path": "nope.txt", "label": "human",
                             "domain": "d", "source": "s", "sha256": "0" * 64}))
    with pytest.raises(ManifestError):
        load_manifest(p)
```

```python
# test_harness.py
import hashlib, pytest
from agd.eval.manifest import ManifestItem
from agd.eval.harness import calibrate_expert, evaluate_expert, LeakageError
from agd.experts.heuristic_text import HeuristicTextExpert

def items(prefix, label, n):
    out = []
    for i in range(n):
        t = f"{prefix} sample {i} " + " ".join(f"tok{(i * j) % 311}" for j in range(160))
        out.append(ManifestItem(id=f"{prefix}{i}", sha256=hashlib.sha256(t.encode()).hexdigest(),
                                label=label, domain="text:en:general", source="unit", text=t, path=None))
    return out

def test_calibrate_then_evaluate_and_leakage_guard():
    ex = HeuristicTextExpert(); cal_items = items("cal", "human", 220)
    cal = calibrate_expert(ex, cal_items, domain="text:en:general", corpus_id="u", frozen_at="2026-12-01")
    res = evaluate_expert(ex, items("testh", "human", 60) + items("testa", "ai", 60), cal)
    assert res["n"] == 120 and 0.0 <= res["auroc"] <= 1.0 and res["calibration_corpus"] == "u"
    with pytest.raises(LeakageError):
        evaluate_expert(ex, cal_items[:10] + items("testa", "ai", 5), cal)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/agd/eval -v`
Expected: FAIL

- [ ] **Step 3: Implement `manifest.py`, `metrics.py`, `harness.py`, `__main__.py`** (argparse; registry default berisi `HeuristicTextExpert`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/agd/eval -v`
Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add agd/eval tests/agd/eval
git commit -m "feat(eval): add fail-loud manifests, metrics with bootstrap CI, leakage-guarded harness"
```

---

### Task 12: Pembersihan klaim dan legacy

**Files:**
- Modify: `README.md` (ganti bagian `## Benchmark Results` sampai sebelum `## Quick Start`; perbarui Quick Start dan Architecture), `models/registry.json`, `CHANGELOG.md` (tambahkan entri `[3.0.0a0]`)
- Move: `tools/` → `legacy/tools/` (`git mv`); hapus `legacy/tools/benchmark.py`
- Create: `legacy/README.md`
- Test: `tests/agd/test_repo_honesty.py`

**Interfaces:**
- Consumes: CLI dari Task 11 (dirujuk di README)
- Produces: README yang hanya memuat klaim terukur; `models/registry.json` dengan skema `{"models": [{"id", "name", "modality", "status": "planned"|"experimental"|"measured", "eval_report": str|null, ...}]}`. Field `performance` hanya boleh ada bila `status == "measured"` dan `eval_report` menunjuk file yang ada.

- [ ] **Step 1: Write the failing test**

```python
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

def test_registry_has_no_unmeasured_metrics():
    for m in json.loads((ROOT / "models/registry.json").read_text())["models"]:
        if "performance" in m:
            assert m["status"] == "measured" and (ROOT / m["eval_report"]).exists()

def test_unverified_claims_removed():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for claim in ["Evaluated on 500+ samples", "**Detected**", "| Low |", "27 independent"]:
        assert claim not in readme
    assert "python -m agd.eval" in readme

def test_random_benchmark_removed():
    assert not (ROOT / "tools/benchmark.py").exists()
    assert not (ROOT / "legacy/tools/benchmark.py").exists()
    assert (ROOT / "legacy/README.md").exists()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/agd/test_repo_honesty.py -v`
Expected: FAIL (3 failed)

- [ ] **Step 3: Edit the files**

- **README:** bagian benchmark diganti dengan "Status: under re-evaluation". Di bagian itu jelaskan konsep mesin bukti (band, e-value, abstain), lalu rujuk ke spec dan ke laporan audit. Quick Start diganti dengan: `pip install -e ".[dev]"`, `python -m agd.eval calibrate ...`, `uvicorn core.main:app`, `docker compose up`.
- **Registry:** keempat model lama diberi `"status": "planned"` dan `"eval_report": null`, dan field `performance` dihapus. Tambahkan entri `heuristic-text` dengan `"status": "experimental"`.
- **`legacy/README.md`:** berisi peringatan bahwa skrip di folder itu menghasilkan angka yang tidak valid (fallback data sintetis, tuning threshold pada test set), dengan rujukan ke §3.2 laporan audit.

- [ ] **Step 4: Run all tests and lint**

Run: `python -m pytest && ruff check agd tests/agd`
Expected: semua test lulus; `All checks passed!`

- [ ] **Step 5: Commit**

```bash
git add -A README.md models/registry.json CHANGELOG.md legacy tools tests/agd/test_repo_honesty.py
git commit -m "docs: remove unverified claims, move invalid benchmark tools to legacy"
```

---

## Plan berikutnya (masing-masing akan ditulis sebagai plan terpisah setelah Plan 1 selesai)

Urutan dan kriteria keluarnya ada di spec §10:

1. **Plan 2**: Expert teks v2
2. **Plan 3**: Gambar v2
3. **Plan 4**: Router provenance dan watermark
4. **Plan 5**: Suara v2
5. **Plan 6**: Video, dokumen, musik, kode
6. **Plan 7**: Orkestrator
7. **Plan 8**: Konteks dan agen
8. **Plan 9**: AGD-Bench-ID
9. **Plan 10**: Web UI dan SDK

Semua plan berikutnya memakai kontrak `Expert` → `ExpertOutput` → `HumanNullCalibrator` → `EvidenceLedger` → `Report` dari Plan 1 tanpa mengubahnya. Kontrak ini sengaja dibuat stabil supaya expert yang jauh lebih kuat bisa dipasang tanpa menyentuh gateway.
