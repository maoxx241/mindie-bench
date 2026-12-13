"""Per-process mounts never write to a provider home or an editable worktree."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

from mindie_bench.runner.native_mount import (
    READ_ONLY_TOOLS,
    DshShell,
    NativeMount,
    ReadOnlyCatalog,
    acp_servers,
    codex_cmd,
    codex_trial_env,
    dsh_cmd,
    dsh_shell,
)


@pytest.mark.parametrize("host", ["codex", "dsh", "agy"])
@pytest.mark.parametrize("surface", ["remote", "all"])
def test_read_only_catalog_checks_upstream_then_advertises_only_callable_operations(host, surface):
    from mindie_bench.host_acceptance.source import CATALOGS

    catalog = ReadOnlyCatalog(host, surface)
    full = CATALOGS[host]
    expected = full if surface == "all" else full - {"kb_query", "kb_explain"}
    tools = [dict(name=name, inputSchema={"type": "object"}) for name in sorted(expected)]
    visible = catalog.project(dict(tools=tools))["tools"]
    assert {tool["name"] for tool in visible} == expected & READ_ONLY_TOOLS
    assert bool({"kb_query", "kb_explain"} & catalog.allowed) == (surface == "all")
    assert all(tool["inputSchema"] == {"type": "object"} for tool in visible)
    for invalid in (tools[:-1], [*tools, tools[0]], tools[:-1] + [tools[0]]):
        with pytest.raises(ValueError):
            catalog.project(dict(tools=invalid))
    with pytest.raises(ValueError):
        catalog.project(dict(tools=tools, nextCursor="more"))
    assert catalog.project(dict(tools=tools))["tools"] == visible


def test_dsh_out_of_scope_call_has_receipt_and_subsequent_reads_remain_available():
    catalog = ReadOnlyCatalog("dsh", "all")
    call = dict(jsonrpc="2.0", id=0, method="tools/call", params=dict(name="remote_bash"))
    response = catalog.rejection(call)
    assert response["id"] == 0 and response["result"]["isError"] is True
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["effect_state"] == "not_applied"
    assert payload["error_code"] == "outside_trial_scope"
    assert "op_id" not in payload
    read = dict(call, id="next", params=dict(name="kb_query"))
    assert catalog.rejection(read) is None
    assert ReadOnlyCatalog("dsh", "remote").rejection(read)["id"] == "next"
    assert catalog.rejection(dict(method="notifications/initialized")) is None
    with pytest.raises(ValueError):
        catalog.rejection(dict(call, id=None))


@pytest.fixture
def mount():
    if os.name != "posix":
        pytest.skip("Native broker requires POSIX AF_UNIX")
    with (
        tempfile.TemporaryDirectory() as directory,
        contextlib.closing(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)) as server,
    ):
        path = Path(directory).resolve() / 'kb ".sock'
        server.bind(str(path))
        server.listen()
        yield NativeMount(path, frozenset({"kb_query", "kb_explain"}))


def test_native_mounts_differ_only_by_registration(tmp_path, mount):
    work = tmp_path / "work"
    work.mkdir()
    explicit = codex_cmd("question", work, mount)
    cfg = next(arg for arg in explicit if arg.startswith("mcp_servers."))
    table = tomllib.loads(cfg)["mcp_servers"]["mindie"]
    assert table["tools"] == {tool: {"approval_mode": "approve"} for tool in mount.allow_tools}
    assert table["required"] is True and "default_tools_approval_mode" not in table
    assert table["args"] == ["-U", str(mount.socket_path)]
    start = explicit.index(cfg)
    bare = codex_cmd("question", work)
    assert explicit[: start - 1] + explicit[start + 1 :] == bare
    assert "--ignore-user-config" in bare and 'model_reasoning_effort="xhigh"' in bare
    assert "shell_tool" not in bare and "multi_agent" in bare
    assert acp_servers(work, None) == []
    assert acp_servers(work, mount) == [
        {"name": "mindie", "command": table["command"], "args": table["args"], "env": []}
    ]
    configs = []
    for label, endpoint in [("off", None), ("on", mount)]:
        policy = tmp_path / label
        policy.mkdir()
        argv = dsh_cmd("question", policy, work, endpoint)
        patch = Path(argv[argv.index("--patch") + 1])
        assert patch.parent == policy
        configs.append(json.loads(patch.read_text()))
        with pytest.raises(FileExistsError):
            dsh_cmd("question", policy, work, endpoint)
    assert configs[0] == configs[1][:-1]
    disabled = {row["id"] for row in configs[0] if row.get("disabled")}
    assert {"tool-subagent", "tool-subagent-fork", "tool-web", "tool-workflow"} <= disabled
    assert configs[0][0]["config"]["reasoningEffort"] == "max"
    stdio = configs[1][-1]["insert"][0]["config"]
    assert stdio["args"] == table["args"] and stdio["command"] == table["command"]
    assert stdio["failOnStartupError"] and stdio["cwd"] == str(work.resolve())
    assert not list(work.iterdir())


@pytest.mark.parametrize("model", ["deepseek-flash", "deepseek-v4-pro"])
def test_dsh_deployment_is_fixed_in_both_arms(tmp_path, mount, model):
    work = tmp_path / "workspace"
    work.mkdir()
    for name, endpoint in (("bare", None), ("agent", mount)):
        base = tmp_path / name
        base.mkdir()
        cmd = dsh_cmd("question", base, work, endpoint, model=model)
        config = json.loads(Path(cmd[cmd.index("--patch") + 1]).read_text())
        assert config[0]["config"] == {
            "provider": "deepseek-official", "model": model, "reasoningEffort": "max",
        }
        disabled = {row["id"] for row in config if row.get("disabled") is True}
        assert {"tool-goal", "goal-round-driver"} <= disabled
        assert "tool-todo" not in disabled
    with pytest.raises(ValueError, match="deployment"):
        dsh_cmd("question", tmp_path, work, model=" ")
    assert not (tmp_path / "native-dsh.patch.yml").exists()


def test_no_unsafe_mounts_or_policy_overrides(tmp_path, mount):
    with pytest.raises(ValueError):
        NativeMount(mount.socket_path, READ_ONLY_TOOLS | {"remote_bash"})
    with pytest.raises(ValueError):
        NativeMount(Path("relative"))
    with pytest.raises(ValueError):
        NativeMount(tmp_path / "missing").stdio(tmp_path)
    fake = tmp_path / "fake"
    fake.touch()
    with pytest.raises(ValueError):
        NativeMount(fake).stdio(tmp_path)
    with pytest.raises(ValueError):
        mount.stdio(mount.socket_path.parent)
    with pytest.raises(ValueError):
        dsh_cmd("q", tmp_path, tmp_path, mount)
    with pytest.raises(ValueError):
        codex_cmd("q", tmp_path, permissions=())


def test_codex_heredoc_temp_stays_in_workspace(tmp_path):
    work = tmp_path / "path with space"
    work.mkdir()
    env = {"TMPDIR": "unwritable", "TMPPREFIX": "external"}
    fresh = codex_trial_env(work, env)
    assert env["TMPPREFIX"] == "external"
    argv = codex_cmd("request", work)
    setting = next(item for item in argv if item.startswith("shell_environment_policy.set="))
    scoped = tomllib.loads(setting)["shell_environment_policy"]["set"]
    assert scoped["TMPPREFIX"] == fresh["TMPPREFIX"]
    assert Path(fresh["TMPPREFIX"]).parent == work.resolve()


def profile(workspace):
    # The dsh-sandbox-local runnerCommand interface sends this exact profile.
    return [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--unshare-pid",
        "--proc",
        "/proc",
        "--die-with-parent",
        "--tmpfs",
        "/tmp",
        "--bind",
        str(workspace),
        str(workspace),
        "--",
        "bash",
        "-c",
        "echo ok",
    ]


def test_dsh_accepts_only_the_expected_workspace_bind_and_shell(tmp_path):
    root = tmp_path.resolve()
    work = root / "trial"
    work.mkdir()
    shell = DshShell(work, root / "shell.sock")
    args = profile(work)
    assert shell.validate([str(work), args]) == (work, "echo ok")
    with pytest.raises(ValueError):
        shell.patch()
    for rejected in (
        [str(root), args],
        [str(work), profile(root)],
        [str(work), args + ["extra"]],
        [str(work), args[:-3] + ["other", "-c", "true"]],
        [str(work), args[:-1] + ["nul\x00"]],
        [str(work), []],
        [str(work), None],
        [str(work)],
        {},
    ):
        with pytest.raises(ValueError):
            shell.validate(rejected)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt runner")
def test_mac_host_and_shell_have_distinct_profiles():
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        base = Path(root).resolve()
        work = base / "trial"
        work.mkdir()
        with dsh_shell(base, work, 10) as runner:
            priv = base / "private"
            (priv / "scope").write_text("private")
            outer = base / "host.sb"
            outer.write_text(
                f'(version 1)\n(allow default)\n(deny file-read* file-write* (subpath "{priv}"))\n'
            )
            cmd = dsh_cmd("test shell adapter", base, work, shell=runner)
            plugin = json.loads(Path(cmd[3]).read_text())[-1]
            assert plugin["name"] == "@deepseek-ai/dsh-sandbox-local"
            allowed = profile(work)
            allowed[-1] = (
                "test ! -r ../private/scope && test ! -w ../private && "
                "echo workspace > edited && cat edited && echo note >&2 && exit 7"
            )
            args = ["/usr/bin/sandbox-exec", "-f", str(outer), *plugin["config"]["runnerCommand"]]
            proc = subprocess.run(
                [*args, *allowed],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=8,
                env={"PATH": "/usr/bin:/bin", "HOME": str(work), "LANG": "en_US.UTF-8"},
            )
            assert proc.returncode == 7
            assert (proc.stdout, proc.stderr) == ("workspace\n", "note\n")
            assert (work / "edited").read_text() == "workspace\n"
        assert not runner.endpoint.exists()
