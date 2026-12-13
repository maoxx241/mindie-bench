"""Per-session native clients for public, isolated trials.

[Role] Build Codex/DSH commands and an AGY ACP stdio registration. A control arm
passes no mount and receives the same model and workspace policy.
[Invariants] The caller owns the OS sandbox and private broker. The broker must
enforce the tool allowlist itself, including on every DSH reconnect. A configured
tool, actual SDK receipt and use in a solution are three separate observations.
[Timeouts & Locks] The caller owns the trial clock. The optional local DSH runner
also checks a monotonic deadline and a disconnected client before each output read.
[Side-Effect Policy] Create a DSH patch outside the worktree. On macOS the optional
shell adapter uses a private Unix socket and the controller's native OS sandbox.
No login material, user config, corpus text or task-specific instructions.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import selectors
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from mindie_bench.evaluation.unified_knowledge import UNIFIED_TOOLS
from mindie_bench.host_acceptance.source import CATALOGS
from mindie_bench.runner.dsh_catalog import DSH_GOAL_PLUGINS
from mindie_bench.runner.handoff_pilot import ROUTES
from mindie_bench.runner.sandbox import native_command
from mindie_bench.runner.termination import spawn_owned_popen, terminate_process_group

ROUTE = {route.host: route for route in ROUTES}
READ_ONLY_TOOLS = frozenset(
    {
        "kb_query",
        "kb_explain",
        "remote_read",
        "remote_glob",
        "remote_ls",
        "remote_grep",
        "remote_read_file",
        "remote_find_by_name",
        "remote_list_dir",
        "remote_grep_search",
    }
)
_DSH_DISABLED = (
    *DSH_GOAL_PLUGINS,
    "tool-subagent",
    "tool-subagent-fork",
    "tool-subagent-control",
    "tool-subagent-list-agents",
    "tool-workflow",
    "tool-web",
)


@dataclass(frozen=True)
class ReadOnlyCatalog:
    """Project a verified SDK catalog into the CPU workspace's actual permissions.

    Check the full upstream catalog on *every* connection. A model calling an
    unavailable operation receives a correlated MCP error and can continue with
    local development. The broker never forwards the rejected operation.
    """

    host: str
    surface: str

    def __post_init__(self) -> None:
        if self.host not in CATALOGS or self.surface not in {"remote", "all"}:
            raise ValueError("expected a supported native host and SDK surface")

    @property
    def expected(self) -> frozenset[str]:
        tools = CATALOGS[self.host]
        return frozenset(tools - UNIFIED_TOOLS if self.surface == "remote" else tools)

    @property
    def allowed(self) -> frozenset[str]:
        return self.expected & READ_ONLY_TOOLS

    def project(self, result: dict) -> dict:
        tools = result.get("tools")
        if (not isinstance(tools, list) or result.get("nextCursor") is not None
                or not all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in tools)):
            raise ValueError("expected one complete SDK tools/list result")
        if len(tools) != len(self.expected) or {t["name"] for t in tools} != self.expected:
            raise ValueError("SDK catalog differs from the requested surface")
        return {"tools": [t for t in tools if t["name"] in self.allowed]}

    def rejection(self, request: dict) -> dict | None:
        if request.get("method") != "tools/call":
            return None
        params, rpc = request.get("params"), request.get("id")
        if not isinstance(params, dict) or type(rpc) not in (str, int):
            raise ValueError("a tool request needs parameters and a correlated RPC id")
        name = params.get("name")
        if isinstance(name, str) and name in self.allowed:
            return None
        body = dict(error_code="outside_trial_scope", effect_state="not_applied",
                    message="Only listed read-only operations are available. Use local tools for this workspace.")
        return dict(jsonrpc="2.0", id=rpc, result=dict(
            isError=True, content=[dict(type="text", text=json.dumps(body))],
        ))


@dataclass(frozen=True)
class NativeMount:
    """A bound AF_UNIX socket controlled by the caller, outside the editable tree."""

    socket_path: Path
    allow_tools: frozenset[str] = READ_ONLY_TOOLS

    def __post_init__(self) -> None:
        if not isinstance(self.allow_tools, frozenset) or not self.allow_tools <= READ_ONLY_TOOLS:
            raise ValueError("Only read-only MindIE tools may be pre-approved")
        if not self.socket_path.is_absolute() or len(os.fsencode(self.socket_path)) > 103:
            raise ValueError("Use a short absolute Unix socket path")

    def stdio(self, work: Path) -> dict[str, str | list[str]]:
        path = self.socket_path
        if path.is_symlink() or not path.is_socket() or path.resolve().is_relative_to(work.resolve()):
            raise ValueError("Broker must be a bound socket outside the agent workspace")
        return {"command": "/usr/bin/nc", "args": ["-U", str(path)]}


def codex_cmd(
    prompt: str,
    work: Path,
    mount: NativeMount | None = None,
    *,
    permissions: tuple[str, ...] = (
        "-c",
        'default_permissions="trial"',
        "-c",
        'permissions.trial.filesystem={":minimal"="read",":workspace_roots"="write"}',
        "-c",
        "permissions.trial.network.enabled=false",
    ),
) -> list[str]:
    """Use the native login but no user config or rules. Pre-approval is per tool."""
    route = ROUTE["codex"]
    if not permissions:
        raise ValueError("An explicit workspace policy is required")
    args = [
        "codex",
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--json",
        "--model",
        route.model,
        "--skip-git-repo-check",
        "-C",
        str(work.resolve(strict=True)),
        *permissions,
        "--disable",
        "multi_agent",
        "--disable",
        "multi_agent_v2",
        "--disable",
        "plugins",
        "--enable",
        "skip_host_skill_discovery",
        "-c",
        'approval_policy="never"',
        "-c",
        f'model_reasoning_effort="{route.effort}"',
        "-c",
        "allow_login_shell=false",
        "-c",
        "shell_environment_policy.set={TMPPREFIX=" + json.dumps(_zsh_prefix(work)) + "}",
        "-c",
        "features.shell_snapshot=false",
        "-c",
        "project_root_markers=[]",
        "-c",
        'web_search="disabled"',
    ]
    if mount:
        stdio = mount.stdio(work)
        approved = ",".join(k + '={approval_mode="approve"}' for k in sorted(mount.allow_tools))
        args += [
            "-c",
            "mcp_servers.mindie={"
            f"command={json.dumps(stdio['command'])},args={json.dumps(stdio['args'])},"
            "required=true,startup_timeout_sec=30,tool_timeout_sec=60,"
            f"tools={{{approved}}}}}",
        ]
    return [*args, "--", prompt]


def dsh_cmd(
    prompt: str,
    base: Path,
    work: Path,
    mount: NativeMount | None = None,
    *,
    shell: DshShell | None = None,
    model: str = ROUTE["dsh"].model,
) -> list[str]:
    """Call with cwd=work and workspace-write permissions inside the outer sandbox."""
    base, work = base.resolve(strict=True), work.resolve(strict=True)
    if base.is_relative_to(work):
        raise ValueError("DSH policy must be outside the agent workspace")
    if not model or any(c.isspace() for c in model):
        raise ValueError("DSH requires an explicit deployment name")
    route = ROUTE["dsh"]
    rows = [
        {
            "id": "agent-default-model",
            "name": "@deepseek-ai/dsh-agent-default-model",
            "config": {
                "provider": "deepseek-official",
                "model": model,
                "reasoningEffort": route.effort,
            },
        },
        *({"id": name, "disabled": True} for name in _DSH_DISABLED),
    ]
    if shell:
        if shell.workspace != work:
            raise ValueError("A DSH runner belongs to one workspace")
        rows.append(shell.patch())
    if mount:
        rows.append(
            {
                "insert": [
                    {
                        "id": "bench-mcp-mindie",
                        "name": "@deepseek-ai/dsh-mcp-client",
                        "config": {
                            "serverName": "mindie",
                            "transport": "stdio",
                            **mount.stdio(work),
                            "cwd": str(work),
                            "toolCallTimeoutMs": 60000,
                            "failOnStartupError": True,
                        },
                    }
                ]
            }
        )
    patch = base / "native-dsh.patch.yml"
    with patch.open("x", encoding="utf-8") as out:
        # The CLI accepts JSON as a YAML subset. No interpolated YAML or application configuration.
        json.dump(rows, out)
    return ["dsh", "headless", "--patch", str(patch), "--json", "--", prompt]


def acp_servers(work: Path, mount: NativeMount | None) -> list[dict]:
    return [{"name": "mindie", **mount.stdio(work), "env": []}] if mount else []


def _zsh_prefix(work: Path) -> str:
    return str(work.resolve(strict=True) / ".bench-zsh")


def codex_trial_env(work: Path, env: dict[str, str]) -> dict[str, str]:
    """zsh uses TMPPREFIX for here-documents, even when TMPDIR is already set."""
    return {**env, "TMPPREFIX": _zsh_prefix(work)}


# DSH's LocalSandboxProvider passes the selected bwrap profile to a configured
# runnerCommand. A nested Seatbelt application fails even for /usr/bin/true.
# This client only forwards the requested execution to a per-trial controller
# with its own independent, mandatory Seatbelt policy. It never executes it.
_DSH_CLIENT = r"""
import json, os, socket, struct, sys
def run():
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(sys.argv[1])
        sock.sendall(json.dumps([os.getcwd(), sys.argv[2:]]).encode() + b"\n")
        with sock.makefile('rb') as source:
            while True:
                channel, length = struct.unpack('!BI', source.read(5))
                if channel == 0:
                    return length if length <= 255 else 125
                if channel not in (1, 2) or length > 65536:
                    raise ValueError()
                data = source.read(length)
                if len(data) != length:
                    raise EOFError()
                out = sys.stdout.buffer if channel == 1 else sys.stderr.buffer
                out.write(data)
                out.flush()
try:
    sys.exit(run())
except Exception:
    print("MindIE Bench sandbox refusal", file=sys.stderr)
    sys.exit(125)
"""
_DSH_WORKSPACE_WRITE = (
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
)


@dataclass(frozen=True)
class DshShell:
    workspace: Path
    endpoint: Path

    def patch(self) -> dict:
        if not self.endpoint.is_socket() or self.endpoint.resolve() != self.endpoint:
            raise ValueError("A live DSH sandbox socket is required")
        return {
            "id": "sandbox",
            "name": "@deepseek-ai/dsh-sandbox-local",
            "config": {
                "runnerCommand": [
                    "/usr/bin/python3",
                    "-I",
                    "-B",
                    "-S",
                    "-c",
                    _DSH_CLIENT,
                    str(self.endpoint),
                ],
                "runnerFailureSignatures": ["MindIE Bench sandbox refusal", "sandbox-exec: "],
            },
        }

    def validate(self, request: object) -> tuple[Path, str]:
        """Honor only the exact configured profile and shell for this workspace."""
        if not isinstance(request, list) or len(request) != 2:
            raise ValueError("Invalid DSH shell request")
        cwd, argv = request
        prefix = [*_DSH_WORKSPACE_WRITE, str(self.workspace), str(self.workspace), "--", "bash", "-c"]
        if (
            not isinstance(cwd, str)
            or not Path(cwd).is_absolute()
            or not isinstance(argv, list)
            or argv[:-1] != prefix
            or not isinstance(argv[-1], str)
            or "\x00" in argv[-1]
        ):
            raise ValueError("Unexpected DSH confinement profile")
        current = Path(cwd).resolve(strict=True)
        if not current.is_relative_to(self.workspace) or self.workspace.resolve() != self.workspace:
            raise ValueError("DSH shell outside the trial workspace")
        return current, argv[-1]


def _shell_request(
    client: socket.socket,
    runner: DshShell,
    command: list[str],
    env: dict[str, str],
    deadline: float,
    stop: threading.Event,
) -> None:
    """Bound one command and its output. Client disconnect cancels the process group."""
    client.settimeout(2)
    with client.makefile("rb") as stream:
        line = stream.readline(262144)
    if not line.endswith(b"\n") or time.monotonic() >= deadline or stop.is_set():
        return
    cwd, code = runner.validate(json.loads(line))
    process, close = spawn_owned_popen(
        [*command, code],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout and process.stderr
    try:
        with selectors.DefaultSelector() as poller:
            poller.register(client, selectors.EVENT_READ, 0)
            poller.register(process.stdout, selectors.EVENT_READ, 1)
            poller.register(process.stderr, selectors.EVENT_READ, 2)
            remaining = 4 * 1024 * 1024
            while not stop.is_set() and time.monotonic() < deadline:
                for key, _ in poller.select(0.1):
                    if key.data == 0:
                        return
                    data = os.read(key.fd, 65536)
                    if not data:
                        poller.unregister(key.fd)
                        continue
                    remaining -= len(data)
                    if remaining < 0:
                        return
                    client.sendall(bytes([key.data]) + len(data).to_bytes(4, "big") + data)
                if len(poller.get_map()) == 1 and process.poll() is not None:
                    rc = process.returncode
                    client.sendall(b"\0" + (rc if rc >= 0 else 128 - rc).to_bytes(4, "big"))
                    return
    finally:
        close()
        process.stdout.close()
        process.stderr.close()
        if process.poll() is None:
            terminate_process_group(process, term_wait=0.2, kill_wait=1)


@contextlib.contextmanager
def dsh_shell(base: Path, work: Path, timeout: float) -> Iterator[DshShell]:
    """Give a sandboxed DSH frontend an independently confined shell on macOS.

    Use with DSH_PERMISSION_MODE=workspace-write. The outer host profile must
    deny reads of controller and sibling data, including the private directory.
    Only the host-specific client needs network access. Shell calls receive a
    clean environment, no network, and writes limited to work and a fresh temp.
    """
    base, work = base.resolve(strict=True), work.resolve(strict=True)
    if (
        sys.platform != "darwin"
        or base.is_relative_to(work)
        or base.stat().st_mode & 0o077
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Expected private macOS trial base and positive shell budget")
    endpoint = base / "shell.sock"
    private = base / "private"
    private.mkdir(mode=0o700, exist_ok=True)
    if (
        private.resolve() != private
        or private.is_relative_to(work)
        or work.is_relative_to(private)
        or len(os.fsencode(endpoint)) > 103
    ):
        raise ValueError("Expected a short private DSH socket outside the workspace")
    runner = DshShell(work, endpoint)
    stop = threading.Event()
    deadline = time.monotonic() + timeout
    with (
        tempfile.TemporaryDirectory(dir=private) as policy,
        tempfile.TemporaryDirectory(dir=base) as scratch,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
    ):
        command = native_command(
            ["/bin/bash", "--noprofile", "--norc", "-c"],
            read=[],
            write=[work, Path(scratch)],
            cwd=work,
            policy_path=Path(policy) / "shell.sb",
        )
        env = {
            "HOME": scratch,
            "TMPDIR": scratch,
            "LANG": "en_US.UTF-8",
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "GIT_CEILING_DIRECTORIES": str(work.parent),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        listener.bind(str(endpoint))
        listener.listen(8)
        listener.settimeout(0.1)

        def serve():
            while not stop.is_set() and time.monotonic() < deadline:
                try:
                    client, _ = listener.accept()
                except TimeoutError:
                    continue
                with (
                    client,
                    contextlib.suppress(OSError, ValueError, RuntimeError, subprocess.SubprocessError),
                ):
                    _shell_request(client, runner, command, env, deadline, stop)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            yield runner
        finally:
            stop.set()
            thread.join(4)
            endpoint.unlink(missing_ok=True)
            if thread.is_alive():
                raise TimeoutError("DSH shell did not stop within cleanup budget")
