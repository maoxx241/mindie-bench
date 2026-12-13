"""Exercise current kb_* tools through the same private stdio relay used by native trials."""

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import pytest
import yaml
from test_knowledge_broker import CATALOG, request, setup_profile, start_front, stop_front

from mindie_bench.evaluation.broker_knowledge import summarize_broker_knowledge
from mindie_bench.evaluation.strategy_adoption import delivered_explain_refs, observe_strategy_adoption
from mindie_bench.evaluation.unified_knowledge import (
    project_private_preview,
    unified_page,
    unified_preview,
    unified_result,
)
from mindie_bench.models import Group, GroupConfig
from mindie_bench.runner.drivers import driver_for, normalize_tool
from mindie_bench.runner.gateway import Gateway
from mindie_bench.runner.mcp_probe import _probe_unified, probe_servers, supports_default_capability
from mindie_bench.runner.orchestrator import runtime_paths
from mindie_bench.runner.profile_builder import bind_mcp_transport
from mindie_bench.scorer.metrics import trajectory_metrics


def _unit_ref(root: Path, path: Path) -> str:
    """Use the admitted file header independently of the search engine's reply."""
    start, header, _ = path.read_text(encoding="utf-8").split("---\n", 2)
    metadata = yaml.safe_load(header)
    assert not start and metadata["schema"] == "mindie-graded-unit/1"
    assert metadata["id"] == path.stem
    revision = metadata["revision"]
    assert type(revision) is int and revision > 0
    return f"mindie://{path.relative_to(root / 'nodes').with_suffix('').as_posix()}@{revision}"


def _assert_private_spill(profile, call, reply, pins, prerequisites):
    """Compare the actual upstream receipt, private artifact and foreground bytes."""
    log = profile.private_root / "mcp" / call["session_id"] / "protocol.jsonl"
    frames = {
        event["direction"]: event["frame"]
        for event in map(json.loads, log.read_bytes().splitlines())
        if event["frame"].get("id") == call["request_id"]
    }
    assert frames["projected_response"] == reply
    assert hashlib.sha256(json.dumps(reply).encode()).hexdigest() == call["delivered_sha256"]
    upstream = frames["response"]["result"]
    assert upstream["isError"] is False and delivered_explain_refs(upstream) == (None, False)
    raw = json.loads(upstream["content"][0]["text"])
    assert raw["ready_to_apply"] is False and raw["truncated"] is True
    assert raw["units"] == [{"ref": pin, "ready_to_apply": False} for pin in pins]
    assert raw["requires"] == [{"ref": ref, "ready_to_apply": False} for ref in prerequisites]
    assert raw["known_ref_hits"] == []
    spill = raw["spill"]
    path = Path(spill["path"])
    assert str(path) == raw["full_output_path"] and path.resolve().is_relative_to(profile.private_root.resolve())
    contents = path.read_bytes()
    assert len(contents) == spill["bytes"] > spill["threshold_bytes"]
    assert hashlib.sha256(contents).hexdigest() == spill["sha256"]
    saved = json.loads(contents)
    assert saved["op_id"] == raw["op_id"] and [row["ref"] for row in saved["units"]] == pins
    assert [row["ref"] for row in saved["requires"]] == prerequisites
    public = json.dumps(reply)
    for private in (str(profile.private_root), str(path), "full_output_path", "/spills/", "body",
                    "ephemeral_spill", "structuredContent", "structured_content", spill["sha256"]):
        assert private not in public
    return saved


@pytest.mark.parametrize("host", ["codex", "agy", "dsh"])
def test_unified_agent_private_knowledge(case, corpus, host):
    checkout = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not checkout:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a MindIE-Agent source checkout")
    product = Path(checkout).resolve(strict=True)
    config, trial, profile = setup_profile(case, corpus)
    source = product / "corpora"
    # Exercise a multi-unit spill, then read one unit and its real dependencies in two pages.
    unit = (
        source
        / "nodes/agent-engineering/engineering/verification/unit-superpowers-claim-evidence-scope.md"
    )
    feed = profile.private_root / "feeds"
    large = (
        source / "nodes/operators/attention/fia-mla"
        / "unit-ascend-fused-infer-attention-and-flash-mla-c8-sop.md"
    )
    common = source / "nodes/operators/_common"
    dependencies = (
        common / "unit-ascend-910b-a3-memory-alignment-and-tiling-axioms.md",
        common / "unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms.md",
    )
    for entry in (unit, large, *dependencies):
        selected = feed / entry.relative_to(source)
        selected.parent.mkdir(parents=True, exist_ok=True)
        selected.write_bytes(entry.read_bytes())
    for name in ("vocab", "evidence"):
        (feed / name).mkdir()
    (feed / "corpus-manifest.json").write_bytes((source / "corpus-manifest.json").read_bytes())
    profile.knowledge_servers["knowledge"].update(
        command=sys.executable,
        args=["-B", "-m", "mindie_agent", "mcp", "serve", "--surface", "kb", "--host", host],
        env={"PYTHONPATH": str(product), "MINDIE_KB_FEEDS_ROOT": str(feed), "MINDIE_OFFLINE": "1"},
    )
    group = GroupConfig(mcp_servers={"knowledge": config.groups[Group.G2].mcp_servers["knowledge"]})
    paths = runtime_paths(config, profile)
    journal = trial / "broker.jsonl"
    with Gateway(
        config.harness,
        case["spec"],
        case["task"],
        case["repo"],
        journal,
        use_unix_socket=platform.system() == "Linux",
    ) as gateway:
        gateway.attach_knowledge(profile, [*paths, product])
        profile.env["MINDIE_BENCH_GATEWAY"] = gateway.url
        bind_mcp_transport(profile)
        observed = probe_servers(profile, group, paths, trial, gateway)["knowledge"]
        assert observed["tool_names"] == ["kb_explain", "kb_query"]
        assert observed["read_probe"]["tool"] == "kb_query"
        assert observed["explain_probe"]["tool"] == "kb_explain"
        boundary = time.monotonic()
        front = start_front(profile, paths, trial, gateway)
        try:
            init = request(
                front,
                1,
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "bench-test", "version": "1"},
                },
            )
            assert init["result"]["serverInfo"]["hostId"] == host
            front.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
            front.stdin.flush()
            request(front, 2, "tools/list")

            def call(i, name, **kwargs):
                return request(front, i, "tools/call", {"name": name, "arguments": kwargs})

            for identity, blocked in enumerate(
                ("kb_publish", "knowledge_query", "query", "explain"), 30
            ):
                assert call(identity, blocked)["error"]["code"] == -32602
            assert call(4, "kb_query", query="test", limit=1)["result"]["isError"] is True
            result = call(5, "kb_query", query="claim evidence scope", navigation_only=True)["result"]
            card = json.loads(result["content"][0]["text"])["cards"][0]
            assert card["unit_id"] == unit.stem
            result = call(6, "kb_explain", refs=[card["ref"]], intent="reference")["result"]
            [loaded] = json.loads(result["content"][0]["text"])["units"]
            assert loaded["body"].strip() == unit.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
            assert call(7, "kb_explain", refs=[])["result"]["isError"] is True
            pin = _unit_ref(source, large)
            loaded_pin = pin.rsplit("/", 1)[1]
            pins = [pin, card["ref"]]
            reply = call(8, "kb_explain", refs=pins, intent="reference")
            preview = unified_preview("kb_explain", reply["result"])
            assert preview and preview["units"] == [
                {"ref": pin, "unit_id": large.stem}, {"ref": card["ref"], "unit_id": unit.stem}
            ]
            assert preview["ready_to_apply"] is False and "kb_explain" in preview["continuation_hint"]
            assert preview["requires"] == [
                {"ref": _unit_ref(source, dep), "unit_id": dep.stem} for dep in dependencies
            ]
            assert json.loads(reply["result"]["content"][0]["text"]) == preview
            assert delivered_explain_refs(reply["result"]) == (None, False)
            interim = summarize_broker_knowledge(journal, preflight_finished_monotonic_sec=boundary)
            initial = observe_strategy_adoption(candidate_ids=[large.stem], broker_knowledge=interim)
            assert initial["loaded_strategy_refs"] == [] and not initial["loading_observation_complete"]
            refs = [entry["ref"] for entry in preview["requires"]]
            saved = _assert_private_spill(profile, interim["calls"][-1], reply, pins, refs)

            # Recover using only foreground refs. The preview must not deduplicate unread bodies.
            single = dict(refs=[pin], intent="reference", token_budget=3900)
            deps = call(9, "kb_explain", **single)["result"]
            supplied = unified_page("kb_explain", deps)
            assert supplied and supplied["known_ref_hits"] == [] and supplied["units"] == []
            assert supplied["ready_to_apply"] is False and "kb_explain" in supplied["continuation_hint"]
            assert [r["ref"] for r in supplied["requires"]] == refs
            assert delivered_explain_refs(deps) == ([ref.rsplit("/", 1)[1] for ref in refs], False)
            for row, dep, stored in zip(supplied["requires"], dependencies, saved["requires"], strict=True):
                assert row["body"] == stored["body"]
                assert row["body"].strip() == dep.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
            recovered = call(10, "kb_explain", **single)["result"]
            payload = unified_result("kb_explain", recovered)
            assert payload and payload["known_ref_hits"] == refs and payload["requires"] == []
            [target] = payload["units"]
            assert target["ref"] == pin and target["body"] == saved["units"][0]["body"]
            assert target["body"].strip() == large.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
            assert payload["usage"]["snapshot_digest"] == supplied["usage"]["snapshot_digest"]
            assert delivered_explain_refs(recovered) == ([loaded_pin], True)
        finally:
            stop_front(front)
    summary = summarize_broker_knowledge(journal, preflight_finished_monotonic_sec=boundary)
    assert summary["preflight"]["completed_calls"] == 2
    assert (summary["query_count"], summary["explain_count"]) == (2, 5)
    assert summary["admitted_calls"] == summary["completed_calls"] == 7
    assert (summary["successful_calls"], summary["failed_calls"], summary["incomplete_calls"]) == (5, 2, 0)
    assert [c["is_error"] for c in summary["calls"]] == [True, False, False, True, False, False, False]
    assert summary["preview_calls"] == summary["page_calls"] == 1
    bounded, prerequisites, final = summary["calls"][-3:]
    assert bounded["delivery"] == "preview" and bounded["loaded_refs"] == []
    assert not bounded["refs_complete"] and bounded["response_sha256"] != bounded["delivered_sha256"]
    assert prerequisites["loaded_refs"] == [ref.rsplit("/", 1)[1] for ref in refs]
    assert bounded["requested_refs"] == [loaded_pin, card["ref"].rsplit("/", 1)[1]]
    assert prerequisites["delivery"] == "page" and not prerequisites["refs_complete"]
    assert final["loaded_refs"] == prerequisites["requested_refs"] == [loaded_pin]
    assert final["delivery"] == "complete" and final["refs_complete"]
    for inline in (prerequisites, final):
        assert inline["response_sha256"] == inline["delivered_sha256"]
    adoption = observe_strategy_adoption(candidate_ids=[large.stem], broker_knowledge=summary)
    assert adoption["loaded_strategy_refs"] == [loaded_pin]
    assert not adoption["loading_observation_complete"] and adoption["applied_strategy_refs"] is None
    read = summary["calls"][2]
    assert read["requested_refs"] == read["loaded_refs"] == [card["ref"].rsplit("/", 1)[1]]
    assert read["refs_complete"] and read["requested_refs_complete"]


UNIT = "unit-claim-scope"
REF = f"mindie://agent-engineering/verification/{UNIT}@2"


def receipt(*, row=None, **overrides):
    data = (
        dict(
            schema="mindie-kb-explain-result/3",
            op_id="op_0000000000000001",
            effect_state="completed",
            ready_to_apply=False,
            units=[
                dict(ref=REF, unit_id=UNIT, revision=2, body="Check the measured scope.") | (row or {})
            ],
        )
        | overrides
    )
    return {"isError": False, "content": [{"type": "text", "text": json.dumps(data)}]}


def prerequisite_page(**changes):
    dependency = "unit-explain-dependency"
    fields = dict(
        truncated=True, intent="reference", budget_met=False, budget_excluded=[REF],
        matched_count=1, admitted_count=0, omitted_count=1, units=[], known_ref_hits=[],
        usage=dict(snapshot_digest="sha256:" + "a" * 64, estimated_tokens=90),
        requires=[dict(ref=f"mindie://graph/{dependency}@1", unit_id=dependency, revision=1,
                       body="Read this complete prerequisite.", ready_to_apply=False)],
    )
    return receipt(**(fields | changes))


@pytest.mark.parametrize("changes", [
    {"usage": {}}, {"usage": {"estimated_tokens": 12, "snapshot_digest": "wrong"}},
    {"ready_to_apply": True}, {"budget_met": True}, {"omitted_count": 0},
    {"admitted_count": False}, {"matched_count": 2}, {"budget_excluded": None},
    {"full_output_path": "/private/data"}, {"warnings": [{"spill": {"path": "/private/data"}}]},
    {"requires": [{"ref": REF, "unit_id": UNIT, "revision": 2, "body": "", "ready_to_apply": False}]},
    {"requires": [{"ref": REF, "unit_id": UNIT, "revision": 2, "body": "x", "ready_to_apply": True}]},
])
def test_bad_pages_never_load_a_body_or_expose_artifacts(changes):
    raw = prerequisite_page(**changes)
    assert unified_page("kb_explain", raw) is None
    assert delivered_explain_refs(raw) == (None, False)
    safe = project_private_preview("kb_explain", raw)
    assert safe and safe["isError"] and "/private/" not in json.dumps(safe)


def test_only_a_complete_visible_prerequisite_can_advance_a_page():
    raw = prerequisite_page()
    assert unified_result("kb_explain", raw) is None and unified_preview("kb_explain", raw) is None
    assert unified_page("kb_explain", raw)["requires"][0]["body"]
    assert project_private_preview("kb_explain", raw) is None
    assert delivered_explain_refs(raw) == (["unit-explain-dependency@1"], False)
    empty = prerequisite_page(requires=[])
    assert unified_preview("kb_explain", empty) is None
    assert delivered_explain_refs(empty) == ([], False)
    for bad in (raw | {"spill": {}}, raw | {"structuredContent": {"foo": "bar"}},
                raw | {"content": raw["content"] * 2}):
        assert unified_page("kb_explain", bad) is None
        assert project_private_preview("kb_explain", bad)["isError"]


@pytest.mark.tier0
@pytest.mark.parametrize(
    "payload",
    [
        receipt(row={"revision": True}),
        receipt(row={"unit_id": "unit-other"}),
        receipt(row={"ref": f"mindie://../{UNIT}@2"}),
        receipt(row={"body": ""}),
        receipt(row={"_omitted_keys": 1}),
        receipt(truncated=True),
        receipt(truncated=True, full_output_path="/private/data/spills/data.json"),
        receipt() | {"spill": {"path": "/private/data/spills/data.json"}},
        receipt(effect_state="not_applied"),
        receipt(error_code="invalid_argument"),
        receipt(schema="mindie-kb-query-result/3"),
        receipt() | {"isError": True},
        receipt() | {"isError": 0},
        receipt() | {"error": {"code": -32602}},
        receipt() | {"structuredContent": {"units": []}},
    ],
)
def test_unified_errors_and_inconsistent_bodies_never_count_as_loaded(payload):
    assert delivered_explain_refs(payload) == (None, False)
    assert unified_result("kb_explain", payload) is None


@pytest.mark.tier0
def test_probe_requires_both_unified_tools_and_rejects_legacy_aliases():
    assert supports_default_capability("knowledge", ["kb_query", "kb_explain"])
    for name in ("kb_query", "kb_explain", "kb_publish"):
        assert not supports_default_capability("knowledge", [name])
    for name in ("query", "knowledge_query"):
        assert not supports_default_capability("knowledge", [name])
    assert normalize_tool("kb_query", "third_party", {"kb": "knowledge"}) == ("kb_query", None)


@pytest.mark.parametrize("host", ["codex", "dsh"])
@pytest.mark.parametrize("delivery", ["complete", "preview", "page"])
def test_native_knowledge_observations_do_not_promote_delivery_to_adoption(case, host, delivery):
    driver = driver_for(host)
    driver.server_components = {"private": "knowledge"}
    nav = {
        "isError": False,
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "schema": "mindie-kb-query-result/3",
                        "effect_state": "completed",
                        "op_id": "op_2",
                        "cards": [{"unit_id": UNIT, "ref": REF}],
                    }
                ),
            }
        ],
    }
    reply = receipt()
    if delivery == "page":
        reply = prerequisite_page()
    elif delivery == "preview":
        raw = receipt(truncated=True, units=[dict(ref=REF, ready_to_apply=False)])
        reply = project_private_preview("kb_explain", raw)
    for index, (name, args, result) in enumerate(
        [
            ("kb_query", {"query": "verification"}, nav),
            ("kb_explain", {"refs": [REF]}, reply),
        ]
    ):
        if host == "codex":
            driver.consume(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "mcp_tool_call",
                        "id": str(index),
                        "tool": name,
                        "server": "private",
                        "arguments": args,
                        "result": result,
                        "status": "completed",
                    },
                },
                index + 1,
                1,
            )
        else:
            driver.consume(
                {"type": "tool_call", "callId": str(index), "tool": name, "input": args}, index, 1
            )
            driver.consume(
                {"type": "tool_result", "callId": str(index), "result": result, "status": "completed"},
                index + 1,
                1,
            )
    trajectory = driver.trajectory()
    primary, aux = trajectory_metrics(trajectory, case["spec"], case["config"].harness, 3, tier="l2")
    assert (
        primary["foreground_knowledge_queries_count"]
        == primary["foreground_knowledge_explains_count"]
        == 1
    )
    assert aux["knowledge_queries_count"] == aux["knowledge_explains_count"] == 1
    observed = observe_strategy_adoption(candidate_ids=[UNIT], trajectory=trajectory)
    result = trajectory.calls[-1].result_observation
    assert result.classification == "success"
    assert result.classification_reason == ("kb_receipt_completed" if delivery == "complete" else f"kb_{delivery}")
    assert result.knowledge_refs_complete is (delivery == "complete")
    assert aux["knowledge_measurement"]["page_calls"] == int(delivery == "page")
    assert result.knowledge_loaded_refs == {
        "preview": [], "complete": [f"{UNIT}@2"], "page": ["unit-explain-dependency@1"],
    }[delivery]
    # The strategy under evaluation is the target. A different prerequisite
    # is visible in the trajectory but cannot establish loading that strategy.
    assert observed["loaded_strategy_refs"] == ([f"{UNIT}@2"] if delivery == "complete" else [])
    if delivery == "page":
        dependencies = observe_strategy_adoption(candidate_ids=["unit-explain-dependency"], trajectory=trajectory)
        assert dependencies["loaded_strategy_refs"] == ["unit-explain-dependency@1"]
        assert dependencies["loading_observation_complete"] is False
    assert observed["applied_strategy_refs"] is None


@pytest.mark.tier0
def test_private_preview_is_not_a_complete_load_even_with_partial_text():
    path = "/private/spills/example.json"
    raw = receipt(
        truncated=True, full_output_path=path, spill={"path": path}, preview="partial",
        continuation_hint=f"Open {path}", units=[dict(ref=REF, ready_to_apply=False)],
    )
    data = json.loads(raw["content"][0]["text"])
    raw["structuredContent"] = data
    safe = project_private_preview("kb_explain", raw)
    assert safe["isError"] is False and "structuredContent" not in safe
    assert not any(s in json.dumps(safe) for s in (path, "partial", "body", "full_output_path"))
    assert unified_preview("kb_explain", safe)["delivery"] == "preview"
    assert delivered_explain_refs(safe) == (None, False)
    for bad in (
        raw | {"isError": True},
        raw | {"structuredContent": {"spill": data["spill"]}},
        {"isError": False, "content": raw["content"] * 2},
    ):
        error = project_private_preview("kb_explain", bad)
        assert error["isError"] is True and path not in json.dumps(error)
    query = receipt(schema="mindie-kb-query-result/3", cards=[dict(ref=REF, unit_id=UNIT)], truncated=True)
    assert project_private_preview("kb_query", query) is None
    observed = _probe_unified(
        {t["name"]: t for t in CATALOG}, {}, lambda _: None, {3: query, 4: safe}.__getitem__
    )
    assert observed["read_probe"]["delivery"] == "complete"
    assert observed["explain_probe"]["loaded"] is False
    assert observed["explain_probe"]["delivery"] == "preview"
    assert path not in json.dumps(observed)


@pytest.mark.tier0
@pytest.mark.parametrize("bad", [
    {"ref": REF},
    {"ref": REF, "ready_to_apply": True},
    {"ref": REF, "ready_to_apply": 0},
    {"ref": REF, "ready_to_apply": False, "unit_id": "unit-wrong"},
    {"ref": REF, "ready_to_apply": False, "body": "secret partial body"},
    {"ref": "mindie://../unit-wrong@2", "ready_to_apply": False},
    {"ref": REF.split("@")[0], "ready_to_apply": False},
    {"ref": REF.replace("@2", "@0"), "ready_to_apply": False},
])
def test_invalid_spill_target_or_prerequisite_is_never_forwarded(bad):
    valid = {"ref": REF, "ready_to_apply": False}
    for group in ("units", "requires"):
        rows = {"units": [valid], "requires": [valid], group: [bad]}
        raw = receipt(**rows, truncated=True, spill={"path": "/private/spills/example.json"})
        assert unified_preview("kb_explain", raw) is None
        assert delivered_explain_refs(raw) == (None, False)
        safe = project_private_preview("kb_explain", raw)
        assert safe["isError"] is True
        assert json.loads(safe["content"][0]["text"]) == {"error_code": "invalid_kb_preview"}


@pytest.mark.tier0
def test_compact_card_and_spilled_navigation_preserve_their_roles_without_delivering_bodies():
    fields = dict(schema="mindie-kb-query-result/3", cards=[], units=[], truncated=True)
    for group in ("foundation_cards", "reference_cards"):
        compact = receipt(**fields, **{group: [{"ref": REF}]})
        assert project_private_preview("kb_query", compact) is None
        nav = unified_result("kb_query", compact)
        assert nav["cards"] == [] and nav[group] == [{"ref": REF}]
        wrong = receipt(**fields, **{group: [{"ref": REF, "unit_id": "unit-unrelated"}]})
        assert unified_result("kb_query", wrong) is None
        raw = receipt(**fields, spill={"path": "/private/hidden"}, **{
            group: [dict(ref=REF, ready_to_apply=False)]
        })
        safe = project_private_preview("kb_query", raw)
        assert "/private" not in json.dumps(safe)
        assert unified_result("kb_query", safe) is None
        preview = unified_preview("kb_query", safe)
        assert preview[group] == [{"ref": REF, "unit_id": UNIT}] and preview["cards"] == []


@pytest.mark.tier0
def test_full_body_rules_are_independent_of_preview_identity_projection():
    pin = dict(ref=REF, ready_to_apply=False)
    raw = receipt(truncated=True, units=[pin])
    safe = project_private_preview("kb_explain", raw)
    assert unified_preview("kb_explain", safe)["units"] == [{"ref": REF, "unit_id": UNIT}]
    for invalid in (
        receipt(truncated=True, ready_to_apply=True, units=[pin]),
        receipt(truncated=True, units=[pin] * 6),
        receipt(truncated=True, units=[pin], requires="malformed"),
        receipt(truncated=True, units=[pin], delivery="complete"),
        receipt(truncated=True, units=[dict(ref=REF, unit_id="unit-wrong")], delivery="preview"),
    ):
        assert project_private_preview("kb_explain", invalid)["isError"] is True
    assert delivered_explain_refs(receipt(units=[pin])) == (None, False)
    assert delivered_explain_refs(receipt(requires=[pin])) == (None, False)
    assert delivered_explain_refs(receipt()) == ([f"{UNIT}@2"], True)
