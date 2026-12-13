import json
import platform

import pytest
from test_knowledge_broker import CATALOG, setup_profile

from mindie_bench.models import Group, GroupConfig
from mindie_bench.runner.gateway import Gateway
from mindie_bench.runner.mcp_probe import probe_servers
from mindie_bench.runner.orchestrator import runtime_paths
from mindie_bench.runner.profile_builder import bind_mcp_transport


def test_preflight_closes_the_parent_backend_before_foreground_admission(case, corpus):
    config, trial, profile = setup_profile(case, corpus)
    paths = runtime_paths(config, profile)
    only_knowledge = GroupConfig(
        mcp_servers={"knowledge": config.groups[Group.G2].mcp_servers["knowledge"]}
    )
    with Gateway(
        config.harness,
        case["spec"],
        case["task"],
        case["repo"],
        trial / "broker.jsonl",
        use_unix_socket=platform.system() == "Linux",
    ) as gateway:
        gateway.attach_knowledge(profile, paths)
        profile.env["MINDIE_BENCH_GATEWAY"] = gateway.url
        bind_mcp_transport(profile)
        observed = probe_servers(profile, only_knowledge, paths, trial, gateway)
        assert observed["knowledge"]["tool_names"] == ["kb_explain", "kb_query"]
        assert observed["knowledge"]["explain_probe"]["loaded"] is True
        assert gateway.knowledge.sessions
        assert all(
            session.closed and session.process.poll() == 0
            for session in gateway.knowledge.sessions.values()
        )
        events = [json.loads(line) for line in (trial / "broker.jsonl").read_text().splitlines()]
        closes = [row for row in events if row["kind"] == "knowledge_session_close"]
        assert len(closes) == 1
        assert closes[0]["returncode"] == 0
        assert closes[0]["pending_requests"] == 0
        assert closes[0]["outcome"] == "completed"
        assert gateway.infrastructure_error is None


@pytest.mark.parametrize("partial", [[], CATALOG[:1], CATALOG[1:]])
def test_original_catalog_failure_survives_a_separate_backend_shutdown_failure(case, corpus, partial):
    config, trial, profile = setup_profile(case, corpus)
    script = case["root"] / "fixture-mcp.py"
    script.write_text(
        script.read_text().replace(repr(CATALOG), repr(partial)) + "\nraise SystemExit(7)\n"
    )
    only_knowledge = GroupConfig(
        mcp_servers={"knowledge": config.groups[Group.G2].mcp_servers["knowledge"]}
    )
    paths = runtime_paths(config, profile)
    with Gateway(
        config.harness,
        case["spec"],
        case["task"],
        case["repo"],
        trial / "broker.jsonl",
        use_unix_socket=platform.system() == "Linux",
    ) as gateway:
        gateway.attach_knowledge(profile, paths)
        profile.env["MINDIE_BENCH_GATEWAY"] = gateway.url
        bind_mcp_transport(profile)
        with pytest.raises(
            ValueError, match="unified knowledge server lacks required tools"
        ) as original:
            probe_servers(profile, only_knowledge, paths, trial, gateway)
        assert any("shutdown also failed" in note for note in original.value.__notes__)
        assert all(
            session.closed and session.process.poll() == 7
            for session in gateway.knowledge.sessions.values()
        )


@pytest.mark.parametrize("arm", ["G1", "G2", "G3"])
@pytest.mark.parametrize("hidden", ["kb_query", "kb_explain", "kb_publish", ""])
def test_remote_surface_cannot_expose_a_second_knowledge_channel(case, hidden, arm):
    import sys

    from test_knowledge_broker import SERVER

    from mindie_bench.models import MCPServer
    from mindie_bench.runner.profile_builder import build_profile

    tools = [{"name": "remote_exec_command"}]
    if hidden:
        tools.append({"name": hidden})
    script = case["root"] / "catalog.py"
    script.write_text(SERVER.replace(repr(CATALOG), json.dumps(tools)))
    config = case["config"].model_copy(deep=True)
    config.runtime_read_paths = [str(script)]
    group = GroupConfig(
        mcp_servers={
            "unified": MCPServer(
                command=sys.executable,
                args=["-I", str(script)],
                component="remote-dev",
                required_tools=["remote_exec_command"],
            )
        }
    )
    config.groups[Group.G1] = group
    trial = case["root"] / "g1"
    trial.mkdir()
    profile = build_profile(trial, case["spec"], Group.G1, config)
    profile.fingerprint["group"] = arm  # exercise just the remote server in each arm
    paths = runtime_paths(config, profile)
    with Gateway(
        config.harness,
        case["spec"],
        case["task"],
        case["repo"],
        trial / "broker.jsonl",
        use_unix_socket=platform.system() == "Linux",
    ) as gateway:
        profile.env["MINDIE_BENCH_GATEWAY"] = gateway.url
        bind_mcp_transport(profile)
        if hidden:
            with pytest.raises(ValueError, match=f"{arm} MCP server .* exposes knowledge tools"):
                probe_servers(profile, group, paths, trial, gateway)
        else:
            assert probe_servers(profile, group, paths, trial, gateway)["unified"]["tool_names"] == [
                "remote_exec_command"
            ]


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (
            "'navigation_only': {'type': 'boolean'}",
            "'navigation_only': {'type': 'string'}",
            "SDK argument types",
        ),
        ("'refs': {'type': 'array'", "'ref': {'type': 'array'", "SDK arguments"),
        ("'minItems': 1", "'minItems': 0", "SDK argument types"),
        ("'additionalProperties': False", "'additionalProperties': True", "input schema"),
        ('"mindie-kb-query-result/3"', '"invalid"', "invalid or failed kb_query"),
        ('"revision":1', '"revision":2', "invalid or failed kb_explain"),
        ('"isError":"error_code" in body', '"isError":True', "invalid or failed kb_query"),
    ],
)
def test_preflight_requires_valid_sdk_inputs_and_receipts(case, corpus, old, new, reason):
    config, trial, profile = setup_profile(case, corpus)
    backend = case["root"] / "fixture-mcp.py"
    original = backend.read_text()
    assert old in original
    backend.write_text(original.replace(old, new))
    group = GroupConfig(mcp_servers={"knowledge": config.groups[Group.G2].mcp_servers["knowledge"]})
    paths = runtime_paths(config, profile)
    with Gateway(
        config.harness,
        case["spec"],
        case["task"],
        case["repo"],
        trial / "broker.jsonl",
        use_unix_socket=platform.system() == "Linux",
    ) as gateway:
        gateway.attach_knowledge(profile, paths)
        profile.env["MINDIE_BENCH_GATEWAY"] = gateway.url
        bind_mcp_transport(profile)
        with pytest.raises(ValueError, match=reason):
            probe_servers(profile, group, paths, trial, gateway)
        assert all(session.closed for session in gateway.knowledge.sessions.values())
