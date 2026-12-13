"""Run the offline, paired MindIE knowledge diagnostic described in unified.md."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import TypedDict

from mindie_agent.knowledge import query_engine
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest
from mindie_agent.knowledge.query_engine import KnowledgeEngine, create_read_engine
from mindie_agent.knowledge.snapshot import build_snapshot

ENGINE = Path(query_engine.__file__).resolve()
CORPUS = ENGINE.parents[2] / "corpora"
VARIANTS = {
    "original": "",
    "dev_context": "\nmax_model_len=131072",
    "dev_tokens": "\n--max-num-batched-tokens 262144",
    "check_model_len": "\n--max-model-len 196608",
    "check_context": "\ncontext_length=524288",
}


class Recovery(TypedDict):
    instance_id: str
    scope: str
    target: str
    query_sha256: str
    naive_rank: int | None
    naive_top5: list[str]
    rank: int | None
    top5: list[str]
    explained: bool
    ready: list[str]
    query_sec: float
    explain_sec: list[float]


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def terms(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9_]+", text.casefold()))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(run[i : i + 2] for i in range(len(run) - 1))
    return words


def rank(target: str, ids: list[str]) -> int | None:
    return ids.index(target) + 1 if target in ids else None


def aggregate(ranks: list[int | None]) -> dict[str, float]:
    hits = [r for r in ranks if r is not None and r <= 5]
    return {
        "n": len(ranks),
        "hit1": hits.count(1),
        "hit3": sum(r <= 3 for r in hits),
        "hit5": len(hits),
        "mrr5": round(sum(1 / r for r in hits) / len(ranks), 4),
    }


def summarize(rows: list[Recovery]) -> dict[str, object]:
    return {
        "none": aggregate([None] * len(rows)),
        "naive": aggregate([r["naive_rank"] for r in rows]),
        "knowledge": aggregate([r["rank"] for r in rows]),
        "explained": sum(r["explained"] for r in rows),
        "any_ready": sum(bool(r["ready"]) for r in rows),
    }


def measure(
    engine: KnowledgeEngine,
    words: dict[str, set[str]],
    instance: str,
    scope: str,
    query: str,
    target: str,
    expected_body: str,
) -> Recovery:
    query_terms = terms(query)
    overlap = {uid: len(query_terms & tokens) for uid, tokens in words.items()}
    naive = sorted((uid for uid in overlap if overlap[uid]), key=lambda uid: (-overlap[uid], uid))
    started = time.perf_counter()
    cards = engine.kb_query(KbQueryRequest(query=query, navigation_only=True)).cards
    query_sec = time.perf_counter() - started
    explain_sec = []
    ids = [card.unit_id for card in cards]
    ready = []
    explained = False
    for card in cards[:5]:
        started = time.perf_counter()
        response = engine.kb_explain(KbExplainRequest(refs=(card.ref,)))
        explain_sec.append(time.perf_counter() - started)
        for unit in response.units:
            if unit.ref != card.ref:
                continue
            if unit.ready_to_apply:
                ready.append(unit.unit_id)
            if unit.unit_id == target:
                explained = unit.body.strip() == expected_body
    return Recovery(
        instance_id=instance,
        scope=scope,
        target=target,
        query_sha256=digest(query.encode()),
        naive_rank=rank(target, naive),
        naive_top5=naive[:5],
        rank=rank(target, ids),
        top5=ids[:5],
        explained=explained,
        ready=ready,
        query_sec=query_sec,
        explain_sec=explain_sec,
    )


def applicability(
    engine: KnowledgeEngine,
    prompt: str,
    target: str,
    ref: str,
    positive: dict[str, object],
    conflict: dict[str, object],
) -> list[dict[str, object]]:
    rows = []
    if len(conflict) != 1 or not conflict.keys() <= positive.keys() or positive | conflict == positive:
        raise ValueError(f"Expected exactly one changed condition for {target}")
    for state, ctx in (("matched", positive), ("unknown", {}), ("mismatch", positive | conflict)):
        cards = engine.kb_query(KbQueryRequest(query=prompt, conditions=ctx, navigation_only=True)).cards
        position = rank(target, [c.unit_id for c in cards])
        result = engine.kb_explain(KbExplainRequest(refs=(ref,), conditions=ctx))
        states = [u.applicability_state for u in result.units if u.ref == ref]
        states.extend(u["applicability_state"] for u in result.unresolved if u["ref"] == ref)
        passed = (
            states == [state]
            and result.ready_to_apply == (state == "matched")
            and (position is None) == (state == "mismatch")
        )
        rows.append(
            dict(
                target=target,
                expected=state,
                states=states,
                rank=position,
                ready=result.ready_to_apply,
                passed=passed,
            )
        )
    return rows


def code_controls(engine: KnowledgeEngine, docs: dict[str, str]) -> list[dict[str, object]]:
    rows = []
    for code in ("507015", "207008", "561002", "161001", "507035"):
        for suffix in ("", " max_model_len=131072"):
            query = f"Ascend CANN ErrCode={code}{suffix}"
            cards = engine.kb_query(KbQueryRequest(query=query, navigation_only=True)).cards
            rows.append(
                dict(
                    query=query,
                    size=len(cards),
                    top_contains_code=bool(cards and code in docs[cards[0].unit_id]),
                    without_code=[c.unit_id for c in cards if code not in docs[c.unit_id]],
                )
            )
    return rows


def probe(manifest: dict, prompts: dict[str, str]) -> dict[str, object]:
    labels = manifest["tasks"]
    scopes = Counter(label["scope"] for label in labels)
    if (
        scopes != {"direct": 5, "adjacent": 9, "unlabelled": 11}
        or len(prompts) != 25
        or set(prompts) != {item["instance_id"] for item in labels}
    ):
        raise ValueError("Expected 25 distinct tasks with frozen scope counts")
    snapshot = build_snapshot(feeds_root=CORPUS)
    if snapshot.snapshot_digest != manifest["snapshot"]:
        raise ValueError(f"Corpus drifted from labelled snapshot: {snapshot.snapshot_digest}")
    # Query variants are independent trials. Session-level dedup would leak earlier answers.
    engine = create_read_engine(snapshot=snapshot, enable_session_dedup=False)
    refs = {u.unit_id: u.ref for u in snapshot.units}
    paths = sorted((CORPUS / "nodes").rglob("unit-*.md"))
    docs = {p.stem: p.read_text(encoding="utf-8") for p in paths}
    if set(docs) != set(refs) or len(paths) != len(refs):
        raise ValueError("Full-text and knowledge candidates must be identical")
    words = {uid: terms(text) for uid, text in docs.items()}
    records: dict[str, list[Recovery]] = {name: [] for name in VARIANTS}
    controls = []
    unlabelled = []
    for label in labels:
        instance = label["instance_id"]
        prompt = prompts[instance]
        if digest(prompt.encode()) != label["prompt_sha256"]:
            raise ValueError(f"Changed task prompt: {instance}")
        if label["scope"] == "unlabelled":
            unlabelled.append(instance)
            continue
        target = label["target"]
        text = docs[target]
        if digest(text.encode()) != label["source_sha256"]:
            raise ValueError(f"Changed target body: {target}")
        body = text.split("\n---\n", 1)[1].strip()
        for variant, suffix in VARIANTS.items():
            records[variant].append(
                measure(engine, words, instance, label["scope"], prompt + suffix, target, body)
            )
        if "conditions" in label:
            controls.extend(
                applicability(
                    engine, prompt, target, refs[target], label["conditions"], label["conflict"]
                )
            )
    if len(controls) != 9:
        raise ValueError("Expected three applicability triplets")
    metrics = {
        variant: {
            group: summarize([r for r in rows if group in ("labelled", r["scope"])])
            for group in ("labelled", "direct", "adjacent")
        }
        for variant, rows in records.items()
    }
    return dict(
        snapshot=snapshot.snapshot_digest,
        documents=len(docs),
        scopes=scopes,
        query_engine_sha256=digest(ENGINE.read_bytes()),
        unlabelled=unlabelled,
        variants=VARIANTS,
        metrics=metrics,
        applicability=controls,
        codes=code_controls(engine, docs),
        records=records,
    )


if __name__ == "__main__":
    if CORPUS.parent != Path(sys.argv[1]) or ENGINE != CORPUS.parent / "mindie_agent/knowledge/query_engine.py":
        raise ValueError("MindIE-Agent resolved outside the selected checkout")
    request = json.load(sys.stdin)
    report = probe(request["manifest"], request["prompts"])
    print(json.dumps(report, allow_nan=False))
