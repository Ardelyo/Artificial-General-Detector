import json
import random
from types import SimpleNamespace

import pytest

from agd.core.abstention import AbstentionPolicy, KnnOOD
from agd.core.evidence import AbstainReason, ExpertOutput, Modality


def out(n_units, emb=None):
    return ExpertOutput(
        expert_id="x", expert_version="1", raw_score=0.1, n_units=n_units, embedding=emb
    )


def _gauss_ref(n, dim, seed=0):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]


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


def test_distance_is_euclidean_to_kth_neighbour():
    ref = [[0.0], [1.0], [3.0], [10.0]]
    ood = KnnOOD.fit(ref, k=2)
    # distances from 2.0: 2, 1, 1, 8 -> sorted 1, 1, 2, 8 -> 2nd nearest is 1
    assert ood.distance([2.0]) == pytest.approx(1.0)
    # distances from 0.0: 0, 1, 3, 10 -> 2nd nearest is 1
    assert ood.distance([0.0]) == pytest.approx(1.0)


def test_threshold_is_leave_one_out_quantile():
    ref = [[0.0], [1.0], [3.0], [10.0]]
    ood = KnnOOD.fit(ref, k=1, quantile=1.0)
    # leave-one-out nearest distances: 1, 1, 2, 7 -> max is 7
    assert ood.threshold == pytest.approx(7.0)
    assert not ood.is_ood([10.0 + 7.0])
    assert ood.is_ood([10.0 + 7.5])


def test_fit_keeps_first_max_reference_rows():
    ref = _gauss_ref(50, 2)
    ood = KnnOOD.fit(ref, k=3, max_reference=20)
    assert len(ood.reference) == 20
    assert ood.reference.tolist() == [list(map(float, r)) for r in ref[:20]]


def test_default_max_reference_is_2000():
    ref = [[float(i)] for i in range(2100)]
    ood = KnnOOD.fit(ref, k=5)
    assert len(ood.reference) == 2000
    assert ood.reference[-1, 0] == 1999.0


def test_to_dict_is_json_serializable_and_distance_roundtrips():
    ood = KnnOOD.fit(_gauss_ref(60, 3, seed=4), k=5, quantile=0.9)
    d = ood.to_dict()
    restored = KnnOOD.from_dict(json.loads(json.dumps(d)))
    assert restored.threshold == ood.threshold
    assert restored.k == ood.k
    for x in ([0.0, 0.0, 0.0], [1.5, -2.0, 0.3], [40.0, 40.0, 40.0]):
        assert restored.distance(x) == ood.distance(x)
        assert restored.is_ood(x) == ood.is_ood(x)


def test_fit_validation():
    with pytest.raises(ValueError):
        KnnOOD.fit([], k=1)
    with pytest.raises(ValueError):
        KnnOOD.fit([1.0, 2.0, 3.0], k=1)  # not 2-D
    with pytest.raises(ValueError):
        KnnOOD.fit([[0.0], [float("nan")]], k=1)
    with pytest.raises(ValueError):
        KnnOOD.fit([[0.0], [float("inf")]], k=1)
    with pytest.raises(ValueError):
        KnnOOD.fit([[0.0], [1.0]], k=0)
    with pytest.raises(ValueError):
        KnnOOD.fit([[0.0], [1.0]], k=2)  # k must be < len(reference)
    with pytest.raises(ValueError):
        KnnOOD.fit([[0.0], [1.0], [2.0]], k=1, quantile=0.0)
    with pytest.raises(ValueError):
        KnnOOD.fit([[0.0], [1.0], [2.0]], k=1, quantile=1.5)


def test_query_dimension_mismatch_raises():
    ood = KnnOOD.fit(_gauss_ref(30, 2), k=3)
    with pytest.raises(ValueError):
        ood.distance([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        ood.is_ood([0.0])


def test_policy_default_min_units():
    pol = AbstentionPolicy()
    cal = SimpleNamespace(ood=None)
    assert pol.check(Modality.IMAGE, out(0), cal) == AbstainReason.TOO_SHORT
    assert pol.check(Modality.IMAGE, out(1), cal) is None
    assert pol.check(Modality.AUDIO, out(1), cal) is None


def test_policy_custom_min_units_missing_modality_defaults_to_one():
    pol = AbstentionPolicy({Modality.IMAGE: 5})
    cal = SimpleNamespace(ood=None)
    assert pol.check(Modality.IMAGE, out(4), cal) == AbstainReason.TOO_SHORT
    assert pol.check(Modality.IMAGE, out(5), cal) is None
    # TEXT is absent from the custom mapping -> 1, not 150
    assert pol.check(Modality.TEXT, out(1), cal) is None


def test_policy_ood_skipped_without_embedding_or_detector():
    pol = AbstentionPolicy()
    cal_ood = SimpleNamespace(ood=KnnOOD.fit(_gauss_ref(30, 1), k=3))
    assert pol.check(Modality.TEXT, out(500, None), cal_ood) is None
    assert pol.check(Modality.TEXT, out(500, [0.0]), cal_ood) is None
    assert pol.check(Modality.TEXT, out(500, [99.0]), SimpleNamespace(ood=None)) is None


def test_too_short_uses_calibrator_min_units_when_stricter():
    pol = AbstentionPolicy()
    strict = SimpleNamespace(ood=None, min_units=300)
    assert pol.check(Modality.TEXT, out(299), strict) == AbstainReason.TOO_SHORT
    assert pol.check(Modality.TEXT, out(300), strict) is None
    lax = SimpleNamespace(ood=None, min_units=10)  # policy minimum still applies
    assert pol.check(Modality.TEXT, out(149), lax) == AbstainReason.TOO_SHORT
    assert pol.check(Modality.TEXT, out(150), lax) is None


def test_min_units_for_modality():
    pol = AbstentionPolicy()
    assert pol.min_units_for(Modality.TEXT) == 150
    assert pol.min_units_for(Modality.IMAGE) == 1
