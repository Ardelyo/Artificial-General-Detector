"""Gateway-level validity simulation (seeded, fast).

A toy expert whose score is an i.i.d. continuous draw for every human item is calibrated
through the real harness (`calibrate_expert`, saved and reloaded through `CalibrationStore`)
on N_CAL human items. Then M_TEST fresh human items go through the real gateway pipeline
(`analyze_payload`). Under the human null the marginal conformal p-value satisfies
P(p <= t) <= t, so:

- the ELEVATED-or-higher rate (E >= 4) is at most p*, where p_to_e(p*) = 4;
- the AI_EVIDENCE-or-higher rate (E >= 1/alpha_triage) is at most alpha_triage.

Each observed rate must stay below its nominal ceiling plus a 4-sigma binomial margin.

With N_CAL < 8111 the largest attainable single-item e-value p_to_e(1/(N_CAL+1)) is below
1/alpha_triage = 100, so AI_EVIDENCE is unreachable here and its observed rate is 0 by
construction; that assertion is a guard, not a measurement of power.
"""

import hashlib
import math
import random

from agd.core.calibration import CalibrationStore, calibration_filename
from agd.core.evalue import p_to_e
from agd.core.evidence import ExpertOutput, Modality
from agd.core.report import ELEVATED_THRESHOLD
from agd.eval.harness import calibrate_expert
from agd.eval.manifest import ManifestItem
from agd.experts.registry import ExpertRegistry
from agd.gateway.pipeline import analyze_payload
from agd.gateway.settings import Settings

DOMAIN = "text:en:general"
N_CAL = 1000
M_TEST = 3000
PAD = " ".join(["w"] * 160)  # passes the 150-word abstention minimum


class ToyExpert:
    """Reads the score written into the text; n_units is the word count."""

    expert_id, version, modality, status = "toy-sim", "1.0", Modality.TEXT, "experimental"

    def analyze(self, payload):
        text = payload.decode() if isinstance(payload, bytes) else payload
        words = text.split()
        return ExpertOutput(expert_id=self.expert_id, expert_version=self.version,
                            raw_score=float(words[1]), n_units=len(words))


def human_text(rng, tag):
    return f"{tag} {rng.gauss(0.0, 1.0)!r} {PAD}"


def _elevated_p_star():
    lo, hi = 1e-9, 1.0  # p_to_e is decreasing on (0, 1]
    for _ in range(200):
        mid = (lo + hi) / 2
        if p_to_e(mid) >= ELEVATED_THRESHOLD:
            lo = mid
        else:
            hi = mid
    return lo


def _ceiling(nominal, m):
    return nominal + 4.0 * math.sqrt(nominal * (1.0 - nominal) / m)


def test_fresh_human_items_respect_nominal_rates(tmp_path):
    rng = random.Random(20261201)
    expert = ToyExpert()
    cal_items = []
    for i in range(N_CAL):
        t = human_text(rng, f"cal{i}")
        cal_items.append(ManifestItem(id=f"cal{i}", sha256=hashlib.sha256(t.encode()).hexdigest(),
                                      label="human", domain=DOMAIN, source="sim", text=t,
                                      path=None))
    cal = calibrate_expert(expert, cal_items, domain=DOMAIN, corpus_id="sim-human",
                           frozen_at="2026-12-01")
    cal.save(tmp_path / calibration_filename(expert.expert_id, DOMAIN))
    store = CalibrationStore(tmp_path)
    assert store.load_all() == []
    registry = ExpertRegistry()
    registry.register(expert)
    settings = Settings()

    elevated = ai = abstained = 0
    for j in range(M_TEST):
        r = analyze_payload(human_text(rng, f"test{j}"), modality=Modality.TEXT, domain=DOMAIN,
                            registry=registry, store=store, settings=settings)
        if r.e_value is None:
            abstained += 1
            continue
        elevated += r.e_value >= ELEVATED_THRESHOLD
        ai += r.e_value >= 1.0 / settings.alpha_triage

    assert abstained == 0
    assert p_to_e(1.0 / (N_CAL + 1)) < 1.0 / settings.alpha_triage  # AI_EVIDENCE unreachable
    p_star = _elevated_p_star()
    assert elevated / M_TEST <= _ceiling(p_star, M_TEST)
    assert ai / M_TEST <= _ceiling(settings.alpha_triage, M_TEST)
    assert elevated > 0  # the simulation actually exercises the ELEVATED band
