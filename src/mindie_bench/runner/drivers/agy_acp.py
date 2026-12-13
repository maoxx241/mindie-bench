"""One isolated Antigravity ACP turn using a client-owned workspace and optional MCP socket.

[Role] Drive ACP directly because print-mode settings cannot register a session-local server.
[Invariants] Bind every permission and event to one session. Never infer KB use from a title,
menu or model text. Only the external broker can attest SDK results. CLI model selection is
not backend identity. A missing token report does not overwrite the host's completion state.
[Timeouts & Locks] One monotonic deadline bounds stdio, plus bounded owned-process cleanup.
[Side-Effect Policy] The caller supplies a minimal environment and outer sandbox. Launch one
native client, never edit its user config, read old transcripts, or record private reasoning.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from mindie_bench.io import digest
from mindie_bench.models import StrictModel, Tokens
from mindie_bench.runner.drivers.native_usage import native_usage
from mindie_bench.runner.host_platform import PipeReader, PipeWriter
from mindie_bench.runner.native_mount import ROUTE, NativeMount, acp_servers
from mindie_bench.runner.termination import spawn_owned_popen, terminate_process_group

_ROUTE = ROUTE["agy"]
_MODEL_FAMILY = _ROUTE.model.removesuffix(f"-{_ROUTE.effort}")
_MAX_MESSAGE = 16 * 1024 * 1024
_MAX_RETRY_SECONDS = 24 * 60 * 60
_QUOTA_NOTICE = re.compile(
    r"(?:\r?\n)?⚠ Individual quota reached\. Please upgrade your subscription to increase your limits\. "
    r"Resets in (?:(?:([0-9]{1,2})h)?([0-5]?[0-9])m)?([0-5]?[0-9])s\.(?:\r?\n)?"
)
_DELEGATION = frozenset({"invoke_subagent", "subagent", "swarm", "spawn_agent", "delegate"})
_LOCAL_ACTIONS = {
    "execute": {"run_command"},
    "edit": {
        "write_to_file",
        "replace_file_content",
        "multi_replace_file_content",
        "edit_file",
        "write_file",
    },
    "read": {"read_file", "view_file", "list_dir"},
    "search": {"find_by_name", "grep_search"},
}


class AcpProtocolError(ValueError):
    """Bounded protocol failure without dumping a provider response or caller text."""


def quota_reset_seconds(answer: str) -> int | None:
    """Recognize only a complete AGY quota notice. The delay is advisory, bounded to one day."""
    match = _QUOTA_NOTICE.fullmatch(answer) if isinstance(answer, str) else None
    if match is None:
        return None
    hours, minutes, seconds = map(int, match.groups("0"))
    delay = hours * 3600 + minutes * 60 + seconds
    return delay if 0 < delay <= _MAX_RETRY_SECONDS else None


class AcpResult(StrictModel):
    """A host error is an infrastructure outcome. Skip grading and retain any reported usage."""

    session_digest: str
    model: str
    effort: str
    completed: bool
    delegated: bool
    denials: int
    tokens: Tokens
    answer: str = Field(repr=False, exclude=True)
    host_error: Literal["quota_exhausted"] | None = None
    retry_after_seconds: int | None = Field(default=None, strict=True, gt=0, le=_MAX_RETRY_SECONDS)

    @model_validator(mode="after")
    def valid_host_error(self):
        if (self.host_error is None) != (self.retry_after_seconds is None):
            raise ValueError("An AGY quota error requires a bounded reset delay")
        if self.host_error is not None and self.completed:
            raise ValueError("An AGY host error cannot be scored as a completed turn")
        return self


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise AcpProtocolError("Expected an ACP object")
    return value


def _rows(value: object) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(r, dict) for r in value):
        raise AcpProtocolError("Expected ACP options")
    return value


def _option(config: dict, category: str) -> dict:
    matches = [r for r in _rows(config.get("configOptions")) if r.get("category") == category]
    if len(matches) != 1:
        raise AcpProtocolError(f"Missing or ambiguous AGY {category} configuration")
    return matches[0]


def _allowed(tool: dict, mount: NativeMount | None) -> bool:
    """AGY exposes the server/tool pair twice. Match both, never a display title or argument text."""
    name, kind = tool.get("name"), tool.get("kind")
    if not isinstance(name, str) or not isinstance(kind, str):
        return False
    if name != "call_mcp_tool":
        return name in _LOCAL_ACTIONS.get(kind, set())
    if mount is None or kind != "execute":
        return False
    args, raw = tool.get("args"), tool.get("rawInput")
    if not isinstance(args, dict) or not isinstance(raw, dict):
        return False
    operation = raw.get("ToolName")
    return (
        raw.get("ServerName") == args.get("ServerName") == "mindie"
        and isinstance(operation, str)
        and operation == args.get("ToolName")
        and operation in mount.allow_tools
    )


class _Client:
    def __init__(
        self, send: Callable[[dict], None], receive: Callable[[], dict], mount: NativeMount | None
    ):
        self.send, self.receive, self.mount = send, receive, mount
        self.seq = 0
        self.session = ""
        self.active = self.delegated = False
        self.denials = 0
        self.text: list[str] = []

    def permission(self, params: dict) -> dict:
        tool = _object(params.get("toolCall"))
        self.delegated |= tool.get("name") in _DELEGATION
        choices = [
            opt.get("optionId")
            for opt in _rows(params.get("options"))
            if opt.get("kind") == "allow_once"
        ]
        if (
            self.active
            and not self.delegated
            and _allowed(tool, self.mount)
            and len(choices) == 1
            and isinstance(choices[0], str)
            and choices[0]
        ):
            return {"outcome": {"outcome": "selected", "optionId": choices[0]}}
        self.denials += 1
        return {"outcome": {"outcome": "cancelled"}}

    def update(self, update: dict) -> None:
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            content = _object(update.get("content"))
            if content.get("type") == "text" and isinstance(content.get("text"), str):
                self.text.append(content["text"])
        elif kind in ("tool_call", "tool_call_update"):
            if update.get("name") in _DELEGATION:
                raise AcpProtocolError("AGY attempted delegation")
        elif kind == "config_option_update":
            self.verify_selection(update)
        # usage_update.used is context size. turnUsage snapshots are cumulative, not additional steps.

    def request(self, method: str, params: dict) -> dict:
        self.seq += 1
        self.send({"jsonrpc": "2.0", "id": self.seq, "method": method, "params": params})
        while True:
            message = _object(self.receive())
            if message.get("jsonrpc") != "2.0":
                raise AcpProtocolError("Invalid ACP envelope")
            incoming = message.get("method")
            if incoming is None:
                if (
                    type(message.get("id")) is not int
                    or message["id"] != self.seq
                    or "error" in message
                    or "result" not in message
                ):
                    raise AcpProtocolError(f"AGY failed or mismatched {method}")
                return _object(message["result"])
            data = _object(message.get("params", {}))
            if incoming in ("session/update", "session/request_permission"):
                if self.session and data.get("sessionId") != self.session:
                    raise AcpProtocolError("AGY event belongs to another session")
            if incoming == "session/update":
                if self.active:
                    self.update(_object(data.get("update")))
                continue
            if "id" not in message:
                continue
            reply = {"jsonrpc": "2.0", "id": message["id"]}
            if incoming == "session/request_permission":
                reply["result"] = self.permission(data)
            else:
                # No client-side file, terminal, credential or network services.
                reply["error"] = {"code": -32601, "message": "Unavailable"}
            self.send(reply)

    @staticmethod
    def verify_selection(config: dict) -> None:
        if (
            _option(config, "model").get("currentValue") != _MODEL_FAMILY
            or _option(config, "thought_level").get("currentValue") != _ROUTE.effort
        ):
            raise AcpProtocolError("AGY did not confirm requested model family and reasoning level")

    def run(self, prompt: str, work: Path) -> AcpResult:
        info = self.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {"name": "mindie-bench", "version": "1.0.0"},
            },
        )
        if info.get("protocolVersion") != 1:
            raise AcpProtocolError("Unsupported ACP version")
        state = self.request(
            "session/new",
            {
                "cwd": str(work),
                "mcpServers": acp_servers(work, self.mount),
            },
        )
        session = state.get("sessionId")
        if not isinstance(session, str) or not session:
            raise AcpProtocolError("Missing AGY session identity")
        self.session = session
        models = _rows(_object(state.get("models")).get("availableModels"))
        thought = _option(state, "thought_level")
        if (
            not any(r.get("modelId") == _ROUTE.model for r in models)
            or not any(r.get("value") == _ROUTE.effort for r in _rows(thought.get("options")))
            or not isinstance(thought.get("id"), str)
        ):
            raise AcpProtocolError("Requested AGY configuration unavailable")
        # The combined model id and thought_level are separate knobs in ACP.
        self.request("session/set_model", {"sessionId": session, "modelId": _ROUTE.model})
        confirmed = self.request(
            "session/set_config_option",
            {
                "sessionId": session,
                "configId": thought["id"],
                "value": _ROUTE.effort,
            },
        )
        self.verify_selection(confirmed)
        self.active = True
        result = self.request(
            "session/prompt",
            {
                "sessionId": session,
                "prompt": [{"type": "text", "text": prompt}],
            },
        )
        self.active = False
        # AGY can end a quota-blocked turn normally after tool calls and billable usage.
        answer = "".join(self.text)
        retry_after = quota_reset_seconds(answer)
        return AcpResult(
            session_digest=digest(session),
            model=_ROUTE.model,
            effort=_ROUTE.effort,
            completed=result.get("stopReason") == "end_turn" and not self.delegated and retry_after is None,
            delegated=self.delegated,
            denials=self.denials,
            tokens=native_usage("agy", result.get("usage")),
            answer=answer,
            host_error="quota_exhausted" if retry_after is not None else None,
            retry_after_seconds=retry_after,
        )


def run_agy(
    prompt: str,
    work: Path,
    env: Mapping[str, str],
    prefix: Sequence[str],
    timeout: float,
    mount: NativeMount | None = None,
) -> AcpResult:
    """One fresh session, no resume, retry or fallback to print-mode instructions."""
    if not prefix or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("AGY requires an outer sandbox and a bounded positive timeout")
    work = work.resolve(strict=True)
    deadline = time.monotonic() + timeout
    proc, close_owner = spawn_owned_popen(
        [
            *prefix,
            "agy",
            "acp",
            "--sandbox",
            "--include-default-customizations=false",
            "--stdio",
            "--disable-telemetry",
        ],
        cwd=work,
        env=dict(env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None and proc.stdout is not None
    writer, reader = PipeWriter(proc.stdin), PipeReader(proc.stdout)
    buf = bytearray()

    def send(message: dict) -> None:
        data = json.dumps(message, ensure_ascii=False).encode() + b"\n"
        writer.write_frame(data, deadline, timeout_message="AGY ACP request deadline")

    def receive() -> dict:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("AGY ACP deadline")
            end = buf.find(b"\n")
            if end > _MAX_MESSAGE or (end < 0 and len(buf) > _MAX_MESSAGE):
                raise AcpProtocolError("Oversized ACP event")
            if end >= 0:
                line = bytes(buf[:end])
                del buf[: end + 1]
                try:
                    return _object(json.loads(line))
                except (UnicodeError, json.JSONDecodeError):
                    raise AcpProtocolError("Malformed ACP event") from None
            timed_out, chunk = reader.read_chunk(remaining)
            if timed_out:
                raise TimeoutError("AGY ACP event deadline")
            if not chunk:
                raise AcpProtocolError("AGY ACP closed before reply")
            buf.extend(chunk)

    try:
        result = _Client(send, receive, mount).run(prompt, work)
        writer.close()
        proc.stdin.close()
        try:
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise TimeoutError("AGY did not close the ACP session") from None
        if code:
            raise AcpProtocolError("AGY returned a failed native exit")
        return result
    finally:
        try:
            if proc.poll() is None:
                terminate_process_group(proc)
        finally:
            close_owner()
            writer.close()
            proc.stdin.close()
            proc.stdout.close()
