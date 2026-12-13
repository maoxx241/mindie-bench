"""Exercise the zero-model relay's single-pin reads with v3 MCP envelopes."""

import json
from types import SimpleNamespace

import pytest
from test_knowledge_broker import CATALOG

from mindie_bench.io import digest
from mindie_bench.runner import mcp_probe

pytestmark = pytest.mark.tier0
TOOLS = {tool["name"]: tool for tool in CATALOG}
SNAPSHOT = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
PIN = "mindie://runtime/graph/unit-graph@1"
DEP = "mindie://runtime/graph/unit-capture@1"


def envelope(data, snapshot=SNAPSHOT):
    usage = {"snapshot_digest": snapshot, "estimated_tokens": 0}
    data = {"op_id": "op_test", "effect_state": "completed", "usage": usage, **data}
    if snapshot is None:
        del data["usage"]
    while True:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        estimate = (len(text.encode("utf-8")) + 3) // 4
        if usage["estimated_tokens"] == estimate:
            return {"isError": False, "content": [{"type": "text", "text": text}]}
        usage["estimated_tokens"] = estimate


def unit(pin):
    uid, rev = pin.rsplit("/", 1)[1].split("@")
    return dict(ref=pin, unit_id=uid, revision=int(rev), body="完整正文", ready_to_apply=False)


def explain(*, dependency=None, seen=(), snapshot=SNAPSHOT, **changes):
    page = dependency is not None
    data = dict(
        schema="mindie-kb-explain-result/3", intent="reference", ready_to_apply=False, truncated=page,
        units=[] if page else [unit(PIN)], requires=[unit(dependency)] if page else [],
        matched_count=1, admitted_count=int(not page), omitted_count=int(page),
        known_ref_hits=list(seen), budget_met=not page, budget_excluded=[PIN] if page else [],
    )
    return envelope(data | changes, snapshot)


def run(sent, *replies, navigation_snapshot=SNAPSHOT):
    query = envelope(dict(schema="mindie-kb-query-result/3", cards=[{"ref": PIN}]), navigation_snapshot)
    responses = dict(enumerate((query, *replies), 3))
    return mcp_probe._probe_unified(TOOLS, {}, sent.append, responses.__getitem__)


@pytest.mark.parametrize("pages", [0, 2])
@pytest.mark.parametrize("navigation_snapshot", [None, SNAPSHOT])
def test_only_the_final_body_counts_and_retries_keep_the_exact_pin(pages, navigation_snapshot):
    sent, replies, seen = [], [], []
    for i in range(pages):
        dep = DEP.replace("capture", f"capture-{i}")
        replies.append(explain(dependency=dep, seen=seen))
        seen.append(dep)
    final = explain(seen=seen)
    result = run(sent, *replies, final, navigation_snapshot=navigation_snapshot)
    assert [req["id"] for req in sent] == list(range(3, 5 + pages))
    assert sent[0]["params"]["name"] == "kb_query"
    for req in sent[1:]:
        assert req["params"] == {"name": "kb_explain", "arguments": {"refs": [PIN], "intent": "reference"}}
    assert result["explain_probe"] == dict(
        tool="kb_explain", status="completed", loaded=True, delivery="complete", response_sha256=digest(final)
    )
    report = json.dumps(result, ensure_ascii=False)
    assert "完整正文" not in report and "unit-capture" not in report


@pytest.mark.parametrize("invalid", [
    explain(dependency=DEP, seen=[DEP]),
    explain(dependency=PIN, seen=[DEP]),
    explain(dependency=DEP, seen=[DEP], requires=[]),
    explain(dependency=DEP + "1", seen=[DEP], budget_excluded=[DEP]),
    explain(dependency=DEP + "1", seen=[DEP], intent="apply"),
    explain(dependency=DEP + "1", seen=[DEP], snapshot=OTHER),
    explain(seen=[DEP], snapshot=OTHER),
    explain(seen=[DEP], snapshot=None),
    explain(seen=[DEP], admitted_count=0),
    explain(seen=[DEP], units=[unit(PIN[:-1] + "2")]),
    explain(seen=[DEP], units=[]),
    explain(seen=[DEP], truncated=True, spill={"path": "/private"}, units=[dict(ref=PIN, ready_to_apply=False)]),
    explain(seen=[]),
])
def test_no_substitution_replay_or_unverified_terminal_receipt(invalid):
    sent = []
    with pytest.raises(ValueError, match="kb_explain"):
        run(sent, explain(dependency=DEP), invalid, navigation_snapshot=None)
    assert len(sent) == 3


def test_snapshot_must_match_navigation_before_the_first_retry():
    sent = []
    with pytest.raises(ValueError, match="snapshot"):
        run(sent, explain(dependency=DEP, snapshot=OTHER))
    assert len(sent) == 2


def test_even_distinct_prerequisites_cannot_extend_the_read_forever():
    sent, replies, seen = [], [], []
    for i in range(mcp_probe._MAX_EXPLAIN_CALLS):
        dep = DEP.replace("capture", f"capture-{i}")
        replies.append(explain(dependency=dep, seen=seen))
        seen.append(dep)
    with pytest.raises(ValueError, match="page limit"):
        run(sent, *replies)
    assert len(sent) == 1 + mcp_probe._MAX_EXPLAIN_CALLS


def test_expired_budget_cannot_start_another_read(monkeypatch):
    sent = []
    clock = iter([0.0, 1.0, 2.0, 60.0])
    monkeypatch.setattr(mcp_probe, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(TimeoutError, match="budget"):
        run(sent, explain(dependency=DEP))
    assert len(sent) == 2
