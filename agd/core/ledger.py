"""Evidence ledger: combines e-values across experts and across hierarchical units.

Units form a forest (sentence -> document -> account -> campaign). A unit either holds
evidence items (a leaf) or child units (an internal node), never both. Child values are
multiplied only when EVERY child edge of the parent is explicitly declared independent;
otherwise the arithmetic mean is used, which is valid under arbitrary dependence.
"""

from __future__ import annotations

from agd.core.evalue import combine_mean, combine_product
from agd.core.evidence import EvidenceItem


class EvidenceLedger:
    def __init__(self) -> None:
        self._items: dict[str, list[EvidenceItem]] = {}
        self._children: dict[str, list[tuple[str, bool]]] = {}
        self._parent: dict[str, str] = {}

    def add_item(self, unit_id: str, item: EvidenceItem) -> None:
        if self._children.get(unit_id):
            raise ValueError(f"unit {unit_id!r} has children and cannot also hold items")
        self._items.setdefault(unit_id, []).append(item)

    def add_child(self, parent_id: str, child_id: str, independent: bool) -> None:
        if parent_id == child_id:
            raise ValueError(f"unit {parent_id!r} cannot be its own child")
        if self._items.get(parent_id):
            raise ValueError(f"unit {parent_id!r} holds items and cannot also have children")
        existing = self._parent.get(child_id)
        if existing is not None:
            if existing == parent_id:
                raise ValueError(f"edge {parent_id!r} -> {child_id!r} already exists")
            raise ValueError(f"unit {child_id!r} already has parent {existing!r}")
        # A cycle exists iff child_id is an ancestor of parent_id (walk up; iterative).
        node: str | None = parent_id
        while node is not None:
            if node == child_id:
                raise ValueError(f"edge {parent_id!r} -> {child_id!r} would create a cycle")
            node = self._parent.get(node)
        self._children.setdefault(parent_id, []).append((child_id, independent))
        self._parent[child_id] = parent_id

    def unit_e_value(self, unit_id: str) -> float | None:
        """E-value of a unit; None if unknown or no usable evidence below it.

        Iterative post-order evaluation, so arbitrarily deep chains are safe.
        """
        values: dict[str, float | None] = {}
        stack: list[tuple[str, bool]] = [(unit_id, False)]
        while stack:
            unit, expanded = stack.pop()
            edges = self._children.get(unit)
            if not edges:
                values[unit] = self._leaf_value(unit)
            elif not expanded:
                stack.append((unit, True))
                stack.extend((child, False) for child, _ in edges)
            else:
                available = [v for child, _ in edges if (v := values[child]) is not None]
                if not available:
                    values[unit] = None
                elif all(independent for _, independent in edges):
                    values[unit] = combine_product(available)
                else:
                    values[unit] = combine_mean(available)
        return values[unit_id]

    def independence_assumptions(self, unit_id: str) -> list[tuple[str, str]]:
        """Independent (parent, child) edges in the subtree of `unit_id`.

        Parent-first traversal, children in insertion order.
        """
        result: list[tuple[str, str]] = []
        stack: list[str] = [unit_id]
        while stack:
            unit = stack.pop()
            edges = self._children.get(unit, [])
            result.extend((unit, child) for child, independent in edges if independent)
            stack.extend(child for child, _ in reversed(edges))
        return result

    def _leaf_value(self, unit_id: str) -> float | None:
        usable = [
            it.e_value
            for it in self._items.get(unit_id, [])
            if it.abstained is None and it.e_value is not None
        ]
        return combine_mean(usable) if usable else None
