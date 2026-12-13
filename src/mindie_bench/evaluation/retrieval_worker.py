"""Query a clean unified engine offline. The controller owns labels and scoring."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

from mindie_agent.knowledge import query_engine
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest
from mindie_agent.knowledge.query_engine import KnowledgeEngine, create_read_engine
from mindie_agent.knowledge.snapshot import build_snapshot

ENGINE = Path(query_engine.__file__).resolve()
CORPUS = ENGINE.parents[2] / "corpora"


def terms(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9_]+", text.casefold()))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(run[i : i + 2] for i in range(len(run) - 1))
    return words


def explain(
    engine: KnowledgeEngine, uid: str, ref: str, body: str, conditions: dict | None = None
) -> dict:
    started = time.perf_counter()
    response = engine.kb_explain(KbExplainRequest(refs=(ref,), conditions=conditions))
    duration = time.perf_counter() - started
    units = [u for u in response.units if u.ref == ref and u.unit_id == uid]
    delivered = len(units) == 1 and units[0].body.strip() == body
    return dict(
        unit_id=uid,
        states=[u.applicability_state for u in units]
        + [u.get("applicability_state") for u in response.unresolved if u["ref"] == ref],
        delivered=delivered,
        budget_excluded=ref in response.budget_excluded,
        minimum_tokens=response.minimum_tokens,
        ready=response.ready_to_apply,
        seconds=duration,
        estimated_tokens=response.usage.estimated_tokens,
    )


def measure(
    engine: KnowledgeEngine,
    query: str,
    words: dict[str, set[str]],
    refs: dict[str, str],
    bodies: dict[str, str],
) -> dict:
    query_terms = terms(query)
    overlap = {uid: len(query_terms & tokens) for uid, tokens in words.items()}
    naive = sorted((uid for uid in overlap if overlap[uid]), key=lambda uid: (-overlap[uid], uid))
    started = time.perf_counter()
    result = engine.kb_query(KbQueryRequest(query=query, navigation_only=True))
    duration = time.perf_counter() - started
    if not result.navigation_only or result.units:
        raise ValueError("Expected a navigation-only response")
    explanations = []
    for card in result.cards[:5]:
        if refs.get(card.unit_id) != card.ref:
            raise ValueError("Navigation reference is outside the frozen snapshot")
        explanations.append(explain(engine, card.unit_id, card.ref, bodies[card.unit_id]))
    return dict(
        query_sha256=hashlib.sha256(query.encode()).hexdigest(),
        query_sec=duration,
        query_estimated_tokens=result.usage.estimated_tokens,
        naive_top5=naive[:5],
        top5=[card.unit_id for card in result.cards[:5]],
        explanations=explanations,
    )


def probe(snapshot_digest: str, queries: list[str], controls: list[dict]) -> dict:
    snapshot = build_snapshot(feeds_root=CORPUS)
    if snapshot.snapshot_digest != snapshot_digest:
        raise ValueError(f"Corpus drifted from labelled snapshot: {snapshot.snapshot_digest}")
    refs = {u.unit_id: u.ref for u in snapshot.units}
    paths = sorted((CORPUS / "nodes").rglob("unit-*.md"))
    docs = {p.stem: p.read_text(encoding="utf-8") for p in paths}
    if docs.keys() != refs.keys() or len(refs) != len(paths) or len(refs) != len(snapshot.units):
        raise ValueError("Full-text and knowledge candidates must be identical")
    words = {uid: terms(text) for uid, text in docs.items()}
    bodies = {uid: text.split("\n---\n", 1)[1].strip() for uid, text in docs.items()}
    # No prompt may suppress a card or body in a subsequent query.
    engine = create_read_engine(snapshot=snapshot, enable_session_dedup=False)
    rows = [measure(engine, query, words, refs, bodies) for query in queries]
    # Pinned controls run after navigation. They do not count as retrieved units.
    applicability = []
    for check in controls:
        uid, positive = check["unit_id"], check["conditions"]
        for ctx in (positive, {}, positive | check["conflict"]):
            result = explain(engine, uid, refs[uid], bodies[uid], ctx)
            applicability.append(dict(conditions=ctx, **result))
    return dict(
        snapshot=snapshot.snapshot_digest,
        documents=len(docs),
        query_engine_sha256=hashlib.sha256(ENGINE.read_bytes()).hexdigest(),
        rows=rows,
        applicability=applicability,
    )


if __name__ == "__main__":
    if CORPUS.parent != Path(sys.argv[1]) or ENGINE != CORPUS.parent / "mindie_agent/knowledge/query_engine.py":
        raise ValueError("MindIE-Agent resolved outside the selected checkout")
    report = probe(**json.load(sys.stdin))
    print(json.dumps(report, allow_nan=False))
