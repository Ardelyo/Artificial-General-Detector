import pytest

from agd.core.evidence import AbstainReason, EvidenceItem
from agd.core.ledger import EvidenceLedger


def item(e, abstained=None):
    return EvidenceItem(
        expert_id="x",
        expert_version="1",
        domain="d",
        raw_score=0.0,
        p_value=None,
        e_value=e,
        abstained=abstained,
    )


def test_items_are_averaged_and_abstained_ignored():
    led = EvidenceLedger()
    led.add_item("doc", item(2.0))
    led.add_item("doc", item(6.0))
    led.add_item("doc", item(None, AbstainReason.TOO_SHORT))
    assert led.unit_e_value("doc") == 4.0


def test_independent_children_multiply_dependent_average():
    led = EvidenceLedger()
    for i, e in enumerate([3.0, 5.0]):
        led.add_item(f"d{i}", item(e))
        led.add_child("campaign", f"d{i}", independent=True)
    assert led.unit_e_value("campaign") == 15.0
    assert led.independence_assumptions("campaign") == [("campaign", "d0"), ("campaign", "d1")]
    led2 = EvidenceLedger()
    for i, e in enumerate([3.0, 5.0]):
        led2.add_item(f"s{i}", item(e))
        led2.add_child("doc", f"s{i}", independent=False)
    assert led2.unit_e_value("doc") == 4.0


def test_all_abstained_unit_is_none_and_mixing_is_rejected():
    led = EvidenceLedger()
    led.add_item("u", item(None, AbstainReason.TOO_SHORT))
    assert led.unit_e_value("u") is None
    with pytest.raises(ValueError):
        led.add_child("u", "v", independent=True)


def test_add_item_to_unit_with_children_is_rejected():
    led = EvidenceLedger()
    led.add_child("p", "c", independent=False)
    with pytest.raises(ValueError):
        led.add_item("p", item(2.0))


def test_self_edge_is_rejected():
    led = EvidenceLedger()
    with pytest.raises(ValueError):
        led.add_child("a", "a", independent=True)


def test_cycle_is_rejected():
    led = EvidenceLedger()
    led.add_child("a", "b", independent=True)
    led.add_child("b", "c", independent=True)
    with pytest.raises(ValueError):
        led.add_child("c", "a", independent=True)


def test_second_parent_is_rejected():
    led = EvidenceLedger()
    led.add_child("a", "c", independent=True)
    with pytest.raises(ValueError):
        led.add_child("b", "c", independent=True)


def test_duplicate_edge_is_rejected():
    led = EvidenceLedger()
    led.add_child("a", "c", independent=True)
    with pytest.raises(ValueError):
        led.add_child("a", "c", independent=False)


def test_rejected_edges_leave_ledger_unchanged():
    led = EvidenceLedger()
    led.add_item("s", item(2.0))
    led.add_child("a", "s", independent=True)
    with pytest.raises(ValueError):
        led.add_child("b", "s", independent=True)
    assert led.unit_e_value("a") == 2.0
    assert led.independence_assumptions("b") == []


def test_unknown_unit_is_none():
    led = EvidenceLedger()
    assert led.unit_e_value("nope") is None
    assert led.independence_assumptions("nope") == []


def test_one_dependent_edge_downgrades_whole_unit_to_mean():
    led = EvidenceLedger()
    led.add_item("s0", item(3.0))
    led.add_item("s1", item(5.0))
    led.add_item("s2", item(10.0))
    led.add_child("doc", "s0", independent=True)
    led.add_child("doc", "s1", independent=True)
    led.add_child("doc", "s2", independent=False)
    assert led.unit_e_value("doc") == 6.0


def test_dependent_edge_with_none_valued_child_still_downgrades_to_mean():
    led = EvidenceLedger()
    led.add_item("s0", item(3.0))
    led.add_item("s1", item(5.0))
    led.add_item("s2", item(None, AbstainReason.TOO_SHORT))
    led.add_child("doc", "s0", independent=True)
    led.add_child("doc", "s1", independent=True)
    led.add_child("doc", "s2", independent=False)
    assert led.unit_e_value("doc") == 4.0


def test_none_valued_independent_child_is_skipped():
    led = EvidenceLedger()
    led.add_item("s0", item(3.0))
    led.add_item("s1", item(None, AbstainReason.EXPERT_ERROR))
    led.add_child("doc", "s0", independent=True)
    led.add_child("doc", "s1", independent=True)
    assert led.unit_e_value("doc") == 3.0


def test_all_children_none_gives_none():
    led = EvidenceLedger()
    led.add_item("s0", item(None, AbstainReason.TOO_SHORT))
    led.add_child("doc", "s0", independent=True)
    assert led.unit_e_value("doc") is None


def test_nested_independence_dependent_edge_elsewhere_gives_mean():
    # campaign -> {doc_a, doc_b} independent; doc_a -> {s0, s1} dependent.
    led = EvidenceLedger()
    led.add_item("s0", item(2.0))
    led.add_item("s1", item(6.0))
    led.add_child("doc_a", "s0", independent=False)
    led.add_child("doc_a", "s1", independent=False)
    led.add_item("doc_b_s", item(5.0))
    led.add_child("doc_b", "doc_b_s", independent=True)
    led.add_child("campaign", "doc_a", independent=True)
    led.add_child("campaign", "doc_b", independent=True)
    assert led.unit_e_value("doc_a") == 4.0
    assert led.unit_e_value("campaign") == 20.0
    # Same shape but the campaign edges are dependent: mean of children.
    led2 = EvidenceLedger()
    led2.add_item("s0", item(2.0))
    led2.add_item("s1", item(6.0))
    led2.add_child("doc_a", "s0", independent=False)
    led2.add_child("doc_a", "s1", independent=False)
    led2.add_item("b", item(5.0))
    led2.add_child("campaign", "doc_a", independent=True)
    led2.add_child("campaign", "b", independent=False)
    assert led2.unit_e_value("campaign") == 4.5


def test_independence_assumptions_include_nested_edges_in_order():
    led = EvidenceLedger()
    led.add_item("s0", item(1.0))
    led.add_item("s1", item(1.0))
    led.add_item("s2", item(1.0))
    led.add_child("campaign", "doc_a", independent=True)
    led.add_child("campaign", "doc_b", independent=False)
    led.add_child("doc_a", "s0", independent=True)
    led.add_child("doc_a", "s1", independent=False)
    led.add_child("doc_b", "s2", independent=True)
    assert led.independence_assumptions("campaign") == [
        ("campaign", "doc_a"),
        ("doc_a", "s0"),
        ("doc_b", "s2"),
    ]
    assert led.independence_assumptions("doc_a") == [("doc_a", "s0")]
    assert led.independence_assumptions("s0") == []


def test_deep_chain_does_not_hit_recursion_limit():
    n = 5000
    led = EvidenceLedger()
    led.add_item(f"u{n}", item(3.0))
    for i in range(n - 1, -1, -1):
        led.add_child(f"u{i}", f"u{i + 1}", independent=False)
    assert led.unit_e_value("u0") == 3.0
    assert len(led.independence_assumptions("u0")) == 0
    led2 = EvidenceLedger()
    led2.add_item(f"u{n}", item(2.0))
    for i in range(n - 1, -1, -1):
        led2.add_child(f"u{i}", f"u{i + 1}", independent=True)
    assert len(led2.independence_assumptions("u0")) == n
    assert led2.unit_e_value("u0") == 2.0


# ---- Ruling 17: marginal e-values are never multiplied ---------------------------------------


def moded(e, p_mode, abstained=None):
    it = item(e, abstained)
    return it.model_copy(update={"p_mode": p_mode})


def test_p_mode_defaults_to_none_and_is_validated():
    assert item(2.0).p_mode is None
    assert moded(2.0, "marginal").p_mode == "marginal"
    with pytest.raises(ValueError):
        EvidenceItem(expert_id="x", expert_version="1", domain="d", raw_score=0.0,
                     p_value=None, e_value=1.0, abstained=None, p_mode="bogus")


def test_marginal_items_downgrade_independent_product_to_mean():
    led = EvidenceLedger()
    for i, e in enumerate([3.0, 5.0]):
        led.add_item(f"d{i}", moded(e, "marginal"))
        led.add_child("campaign", f"d{i}", independent=True)
    assert led.unit_e_value("campaign") == 4.0
    # the declared assumptions are still listed, even though they were not used
    assert led.independence_assumptions("campaign") == [("campaign", "d0"), ("campaign", "d1")]


def test_one_marginal_item_anywhere_below_downgrades():
    led = EvidenceLedger()
    led.add_item("d0", moded(3.0, "conditional"))
    led.add_item("d1", moded(5.0, None))
    led.add_item("d1", moded(5.0, "marginal"))
    for d in ("d0", "d1"):
        led.add_child("campaign", d, independent=True)
    assert led.unit_e_value("campaign") == 4.0


def test_conditional_and_unmarked_items_still_multiply():
    led = EvidenceLedger()
    led.add_item("d0", moded(3.0, "conditional"))
    led.add_item("d1", moded(5.0, None))
    for d in ("d0", "d1"):
        led.add_child("campaign", d, independent=True)
    assert led.unit_e_value("campaign") == 15.0


def test_marginal_downgrade_propagates_to_ancestors():
    led = EvidenceLedger()
    led.add_item("s0", moded(3.0, "marginal"))
    led.add_item("s1", moded(5.0, "conditional"))
    led.add_child("doc", "s0", independent=True)
    led.add_child("doc", "s1", independent=True)
    led.add_item("doc2", moded(2.0, "conditional"))
    led.add_child("account", "doc", independent=True)
    led.add_child("account", "doc2", independent=True)
    assert led.unit_e_value("doc") == 4.0
    assert led.unit_e_value("account") == 3.0  # mean(4, 2), not 4 * 2


def test_abstained_marginal_item_does_not_contribute_or_downgrade():
    led = EvidenceLedger()
    led.add_item("d0", moded(3.0, "conditional"))
    led.add_item("d0", moded(None, "marginal", AbstainReason.TOO_SHORT))
    led.add_item("d1", moded(5.0, "conditional"))
    for d in ("d0", "d1"):
        led.add_child("campaign", d, independent=True)
    assert led.unit_e_value("campaign") == 15.0
