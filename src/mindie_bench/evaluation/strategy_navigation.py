"""Offline navigation for the finite strategy pilot.

[Role] Resolve candidate metadata and pinned inheritance from current corpus nodes.
[Invariants] A missing condition is unknown. Matching is independent of case labels.
[Timeouts & Locks] Pure in-memory projection, no external calls or locks.
[Side-Effect Policy] No writes. Only the continuation receives explanatory bodies.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from mindie_bench.corpus import CorpusNode
from mindie_bench.io import digest


def _matches(expected: object, observed: object) -> bool:
    if isinstance(expected, list):
        return any(_matches(allowed, observed) for allowed in expected)
    if isinstance(expected, dict):
        values = expected.get("exact_set")
        return (
            set(expected) == {"exact_set"} and isinstance(values, list)
            and isinstance(observed, (list, tuple))
            and all(isinstance(value, str) for value in [*values, *observed])
            and len(observed) == len(set(observed)) and set(values) == set(observed)
        )
    if isinstance(expected, str) and re.fullmatch(r">=\d+\.\d+\.\d+", expected):
        if not isinstance(observed, str) or not re.fullmatch(r"\d+\.\d+\.\d+", observed):
            return False
        return tuple(map(int, observed.split("."))) >= tuple(map(int, expected[2:].split(".")))
    return type(expected) is type(observed) and expected == observed


def _estimate(node: CorpusNode) -> int:
    """Pilot accounting uses a fixed approximation of four UTF-8 bytes per token."""
    return (len(node.body.encode()) + 3) // 4


class RoutingIndex:
    def __init__(self, nodes: Sequence[CorpusNode]):
        self.nodes = {node.id: node for node in nodes}
        if not self.nodes or len(nodes) != len(self.nodes):
            raise ValueError("need nonempty, disjoint corpus node identities")
        self.generation = digest({node.ref: node.sha256 for node in nodes})

    def _closure(self, refs: Sequence[str]) -> list[CorpusNode]:
        result: dict[str, CorpusNode] = {}
        visiting: set[str] = set()

        def add(ref: str) -> None:
            ident = ref.split("@", 1)[0]
            node = self.nodes.get(ident)
            if not node or ref not in (node.id, node.ref):
                raise ValueError(f"unresolved strategy revision: {ref}")
            if ident in visiting:
                raise ValueError(f"cyclic strategy inheritance: {ident}")
            if ident in result:
                return
            visiting.add(ident)
            result[ident] = node
            for parent in node.parents:
                add(parent)
            visiting.remove(ident)

        for ref in refs:
            add(ref)
        return list(result.values())

    def cards(self, ids: Sequence[str], *, conditions: Mapping[str, object]) -> list[dict]:
        cards = []
        for ident in ids:
            closure = self._closure([ident])
            node = closure[0]
            missing = sorted(node.conditions.keys() - conditions.keys())
            mismatch = any(
                not _matches(node.conditions[key], conditions[key])
                for key in node.conditions.keys() & conditions.keys()
            )
            cards.append({
                "id": node.id, "ref": node.ref, "title": node.title,
                "triggers": {"keywords": list(node.keywords)},
                "match_status": "mismatch" if mismatch else "condition_unknown" if missing else "matched",
                "missing_conditions": missing,
                "body_token_estimate": _estimate(node),
                "closure_token_estimate": sum(map(_estimate, closure)),
            })
        return cards

    def explain_closure(self, refs: Sequence[str], *, token_budget: int) -> dict:
        closure = self._closure(refs)
        total = sum(map(_estimate, closure))
        if total > token_budget:
            raise ValueError("requested strategy closure exceeds the token budget")
        requested = {ref.split("@", 1)[0] for ref in refs}
        units, requires = [], []
        for node in closure:
            target = units if node.id in requested else requires
            target.append({"id": node.id, "ref": node.ref, "content": node.body})
        return {
            "units": units, "requires": requires, "unresolved": [],
            "usage": {"estimated_tokens": total},
        }
