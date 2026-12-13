"""Unified MindIE source checkout preflight for the local handoff pilot.

[Role] Bind generated launch arguments to an actual stdio tool catalog.
[Invariants] Source checks never stand in for an installed shim or upgrade test.
[Timeouts & Locks] Bound Node inspection and the lifetime of each MCP wire.
[Side-Effect Policy] Temporary service state, no installation or remote tool calls.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mindie_bench.host_acceptance import build_sandbox_env
from mindie_bench.host_acceptance.manifests import MCPServerSpec
from mindie_bench.host_acceptance.mcp_wire import MCPWireSession
from mindie_bench.io import read_json, sha256_file

_COMMON = {"kb_query", "kb_explain"}
_FILES = {
    "remote_read",
    "remote_write",
    "remote_edit",
    "remote_apply_patch",
    "remote_glob",
    "remote_grep",
    "remote_ls",
}
CATALOGS = {
    "codex": _COMMON | _FILES | {"remote_exec_command", "remote_write_stdin"},
    "dsh": _COMMON | _FILES | {"remote_bash", "remote_job"},
    "agy": _COMMON
    | {
        "remote_read_file",
        "remote_write_file",
        "remote_edit_file",
        "remote_apply_patch",
        "remote_find_by_name",
        "remote_grep_search",
        "remote_list_dir",
        "remote_run_command",
        "remote_manage_task",
    },
}


def plugin_path(root: Path, host: str) -> Path:
    folder = root / "plugins/generated" / host
    return folder if host == "dsh" else folder / "plugins/mindie-agent"


def _arguments(plugin: Path, host: str, env: dict[str, str]) -> list[str]:
    if host == "dsh":
        script = (
            'import {buildDshServerSpec} from "./index.mjs";'
            "const {command,args}=buildDshServerSpec();console.log(JSON.stringify({command,args}))"
        )
        spec = json.loads(
            subprocess.check_output(
                ["node", "--input-type=module", "-e", script],
                cwd=plugin,
                env=env,
                timeout=10,
            )
        )
    else:
        manifest = ".mcp.json" if host == "codex" else "mcp_config.json"
        servers = read_json(plugin / manifest)["mcpServers"]
        name = "mindie_agent" if host == "codex" else "mindie-agent"
        if set(servers) != {name}:
            raise ValueError(f"{host}: expected a single {name} server")
        spec = servers[name]
    command = spec["command"].replace("${MINDIE_DATA_HOME}", env["MINDIE_DATA_HOME"])
    if Path(command) != Path(env["MINDIE_DATA_HOME"]) / "current/mindie_shim.py":
        raise ValueError(f"{host}: unexpected launcher")
    if spec["args"] != ["mcp", "serve", "--surface", "all", "--host", host]:
        raise ValueError(f"{host}: unexpected launch arguments")
    return spec["args"]


def _check_surface(root: Path, host: str, surface: str, deadline: float, warnings: list[str]) -> dict:
    expected = {"all": CATALOGS[host], "remote": CATALOGS[host] - _COMMON, "kb": _COMMON}[surface]
    with tempfile.TemporaryDirectory(prefix="mindie-source-") as temp:
        cwd = Path(temp)
        env, _ = build_sandbox_env(cwd)
        args = _arguments(plugin_path(root, host), host, env)
        # For ablations vary only the documented surface value of the validated launcher.
        args[args.index("--surface") + 1] = surface
        env.update(PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
        server = MCPServerSpec(host, sys.executable, ("-m", "mindie_agent", *args), cwd, env, surface)
        wire = MCPWireSession(server)
        try:
            info = wire.initialize(deadline)["serverInfo"]
            names = sorted(t["name"] for t in wire.list_tools(deadline))
            if info["name"] != "mindie-agent" or info["hostId"] != host or names != sorted(expected):
                raise ValueError(f"{host}/{surface}: unexpected host or tools {names}")
            excluded = sorted(CATALOGS[host] - expected)
            for name in excluded:
                result = wire.call_tool(name, {}, deadline)
                error = json.loads(result["content"][0]["text"])
                if (
                    result.get("isError") is not True
                    or error.get("error_code") != "unknown_tool"
                    or error.get("effect_state") != "not_applied"
                ):
                    raise ValueError(f"{host}/{surface}: excluded tool reachable: {name}")
            return {"tools": names, "rejected": excluded}
        finally:
            try:
                wire.close()
            except (OSError, subprocess.SubprocessError) as exc:
                warnings.append(f"{host}/{surface}: {exc}")


def source_acceptance(root: Path, host: str, timeout: float = 60) -> dict:
    """Probe unified plugin sources without claiming installed release acceptance."""
    if host not in CATALOGS:
        raise ValueError("unified source checks support codex, agy and dsh")
    root = root.resolve(strict=True)
    warnings: list[str] = []
    skill = sha256_file(root / "skills/mindie-optimize/SKILL.md")
    if sha256_file(plugin_path(root, host) / "skills/mindie-optimize/SKILL.md") != skill:
        raise ValueError(f"generated skill mismatch for {host}")
    deadline = time.monotonic() + min(60, timeout)
    surfaces = {
        scope: _check_surface(root, host, scope, deadline, warnings) for scope in ("all", "remote", "kb")
    }
    return dict(
        schema="mindie-source-mcp/1",
        host=host,
        skill_sha256=skill,
        surfaces=surfaces,
        cleanup_warning=warnings,
    )
