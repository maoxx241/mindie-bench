"""Native SDK preflight under the actual foreground and private sandbox grants."""

import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.models import CorpusConfig, Group, GroupConfig, MCPServer
from mindie_bench.runner.gateway import Gateway
from mindie_bench.runner.mcp_probe import probe_servers
from mindie_bench.runner.orchestrator import check_read_boundaries, runtime_paths
from mindie_bench.runner.profile_builder import bind_mcp_transport, build_profile


@pytest.mark.parametrize("group", [Group.G0, Group.G1, Group.G2])
def test_unified_sdk_catalog_and_projected_corpus(case, group, monkeypatch):
    monkeypatch.setenv("MINDIE_BENCH_TEST_UNUSED", "offline-test")
    root = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not root:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a local MindIE-Agent checkout")
    agent = Path(root).resolve(strict=True)
    commit = subprocess.check_output(["git", "-C", str(agent), "rev-parse", "HEAD"], text=True).strip()
    config = case["config"].model_copy(deep=True)
    config.agent_root = str(agent)
    config.harness.provider_url = "http://127.0.0.1:1/v1"
    config.harness.api_key_env = "MINDIE_BENCH_TEST_UNUSED"
    config.harness.name = "codex"
    config.component_revisions = {"remote-dev": commit, "knowledge": commit}
    config.corpora["fixture"] = CorpusConfig(path=str(agent / "corpora"), commit=commit)
    case["spec"].mindie_knowledge.same_origin_task_hashes = ["unit-superpowers-claim-evidence-scope"]
    case["spec"].mindie_knowledge.analogical_task_hashes = []
    servers = {}
    if group != Group.G0:
        servers["remote"] = MCPServer(component="remote-dev", command=sys.executable)
    if group == Group.G2:
        servers["knowledge"] = MCPServer(component="knowledge", command=sys.executable)
    config.groups[group] = GroupConfig(mcp_servers=servers)
    trial = case["root"] / "trial"
    trial.mkdir()
    profile = build_profile(trial, case["spec"], group, config)
    paths = runtime_paths(config, profile)
    check_read_boundaries(paths, [agent / "corpora", agent / ".git", profile.private_root])
    with Gateway(
        config.harness, case["spec"], case["task"], case["repo"], trial / "broker.jsonl",
        use_unix_socket=platform.system() == "Linux",
    ) as gateway:
        gateway.attach_knowledge(profile, paths)
        profile.env["MINDIE_BENCH_GATEWAY"] = gateway.url
        bind_mcp_transport(profile)
        observed = probe_servers(profile, config.groups[group], paths, trial, gateway)
        assert set(observed) == set(servers)
        if group != Group.G0:
            assert "remote_exec_command" in observed["remote"]["tool_names"]
            assert all(name.startswith("remote_") for name in observed["remote"]["tool_names"])
        if group == Group.G2:
            assert observed["knowledge"]["tool_names"] == ["kb_explain", "kb_query"]
            assert not list(profile.corpus.rglob("unit-superpowers-claim-evidence-scope.md"))
            assert len(list(profile.corpus.rglob("unit-*.md"))) > 0
            for name in ("vocab-manifest.json", "ascend_compounds.yaml", "cjk_en_aliases.yaml", "stopwords.yaml"):
                assert (profile.corpus / "vocab" / name).read_bytes() == (agent / "corpora" / "vocab" / name).read_bytes()
        assert gateway.model_calls == 0


def test_example_selects_isolated_groups_and_no_external_capture_command():
    from mindie_bench.models import ExperimentConfig

    config = ExperimentConfig.load(Path(__file__).parent.parent / "configs/unified.example.toml")
    assert config.harness.reasoning_effort == "xhigh"
    assert {group: sorted(row.mcp_servers) for group, row in config.groups.items()} == {
        Group.G0: [], Group.G1: ["remote"],
        Group.G2: ["knowledge", "remote"], Group.G3: ["knowledge", "remote"],
    }
    with pytest.raises(ValueError):
        GroupConfig.model_validate({"capture_command": ["external-adapter"]})


def test_only_supported_surfaces_can_be_registered_in_native_trials(case):
    from mindie_bench.runner.mcp_probe import supports_default_capability

    for invalid in ("coordinator", "npu-top", "native-tools"):
        with pytest.raises(ValueError):
            MCPServer(component=invalid, command=sys.executable)
        assert not supports_default_capability(invalid, {"remote_exec_command"})
    for tools in ({"bash"}, {"remote_exec_command", "kb_query"}, {"remote_bash", "remote_manage_task"}):
        assert not supports_default_capability("remote-dev", tools)

    config = case["config"]
    config.backend = "native"
    config.harness.provider_url = "http://127.0.0.1:1/v1"
    config.harness.api_key_env = "MINDIE_BENCH_TEST_UNUSED"
    config.harness.name = "codex"
    case["spec"].task.evidence = "verified"
    config.groups[Group.G1] = GroupConfig(
        mcp_servers={"remote": MCPServer(command=sys.executable, component="remote-dev")},
    )
    trial = case["root"] / "unbound"
    trial.mkdir()
    with pytest.raises(ValueError, match="pinned unified agent_root"):
        build_profile(trial, case["spec"], Group.G1, config)


def test_remote_surfaces_match_all_sdk_adapter_families(monkeypatch):
    from mindie_bench.remote_tools import REMOTE_SURFACES

    root = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not root:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a local MindIE-Agent checkout")
    monkeypatch.syspath_prepend(root)
    from mindie_agent.mcp.adapters import get_adapter

    for host, names in REMOTE_SURFACES.items():
        adapter = get_adapter({"dsh": "canonical", "claude-code": "claude_wb"}.get(host, host))
        assert names == {row["name"] for row in adapter.list_tools(surface="remote")}
