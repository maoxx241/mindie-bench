"""Exercise current kb_* tools through the same private stdio relay used by native trials."""

import json
import os
import platform
import sys
import time
from pathlib import Path

import pytest
from test_knowledge_broker import CATALOG, request, setup_profile, start_front, stop_front

from mindie_bench.evaluation.broker_knowledge import summarize_broker_knowledge
from mindie_bench.evaluation.strategy_adoption import delivered_explain_refs, observe_strategy_adoption
from mindie_bench.evaluation.unified_knowledge import (
    project_private_preview,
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


@pytest.mark.parametrize("host", ["codex", "agy", "dsh"])
def test_unified_agent_private_knowledge(case, corpus, host):
    checkout = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not checkout:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a MindIE-Agent source checkout")
    product = Path(checkout).resolve(strict=True)
    config, trial, profile = setup_profile(case, corpus)
    source = product / "corpora"
    # Exercise one small unit and one oversized unit with its actual inherited dependencies.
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
    for entry in (
        unit,
        large,
        common / "unit-ascend-910b-a3-memory-alignment-and-tiling-axioms.md",
        common / "unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms.md",
    ):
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
            assert loaded["body"].strip() == unit.read_text().split("\n---\n", 1)[1].strip()
            assert call(7, "kb_explain", refs=[])["result"]["isError"] is True
            pin = f"mindie://operators/attention/fia-mla/{large.stem}@2"
            reply = call(8, "kb_explain", refs=[pin], intent="reference")
            preview = unified_preview("kb_explain", reply["result"])
            assert preview and preview["units"] == [{"ref": pin, "unit_id": large.stem}]
            assert delivered_explain_refs(reply["result"]) == (None, False)
            for private in (str(profile.private_root), "full_output_path", "/spills/", "body"):
                assert private not in json.dumps(reply)
        finally:
            stop_front(front)
    summary = summarize_broker_knowledge(journal, preflight_finished_monotonic_sec=boundary)
    assert summary["preflight"]["completed_calls"] == 2
    assert (summary["query_count"], summary["explain_count"]) == (2, 3)
    assert [c["is_error"] for c in summary["calls"]] == [True, False, False, True, False]
    assert summary["preview_calls"] == 1
    bounded = summary["calls"][-1]
    assert bounded["delivery"] == "preview" and bounded["loaded_refs"] == []
    assert not bounded["refs_complete"] and bounded["response_sha256"] != bounded["delivered_sha256"]
    adoption = observe_strategy_adoption(candidate_ids=[large.stem], broker_knowledge=summary)
    assert adoption["loaded_strategy_refs"] == [] and not adoption["loading_observation_complete"]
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
def test_native_knowledge_observations_do_not_promote_delivery_to_adoption(case, host):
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
    for index, (name, args, result) in enumerate(
        [
            ("kb_query", {"query": "verification"}, nav),
            ("kb_explain", {"refs": [REF]}, receipt()),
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
    assert observed["loaded_strategy_refs"] == [f"{UNIT}@2"]
    assert observed["applied_strategy_refs"] is None


@pytest.mark.tier0
def test_private_preview_is_not_a_complete_load_even_with_partial_text():
    path = "/private/spills/example.json"
    raw = receipt(
        truncated=True, full_output_path=path, spill={"path": path}, preview="partial",
        continuation_hint=f"Open {path}",
    )
    data = json.loads(raw["content"][0]["text"])
    raw["structuredContent"] = data
    safe = project_private_preview("kb_explain", raw)
    assert safe["isError"] is False and "structuredContent" not in safe
    assert not any(s in json.dumps(safe) for s in (path, "partial", "body", "full_output_path"))
    assert unified_preview("kb_explain", safe)["delivery"] == "preview"
    assert delivered_explain_refs(safe) == (None, False)
    for bad in (raw | {"isError": True}, raw | {"structuredContent": {"spill": data["spill"]}}):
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
