"""Strict MCP stdio session for the current MindIE-Agent server.

Each operation shares the caller's monotonic deadline. Neither stderr nor a
non-protocol preamble can be accepted as a tool result.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mindie_bench.host_acceptance import HostAcceptanceError
from mindie_bench.host_acceptance.manifests import MCPServerSpec
from mindie_bench.runner.host_platform import (
    PipeReader,
    PipeWriter,
    is_windows_store_stub,
    subprocess_window_kwargs,
    which_native,
)

_MAX_FRAME_BYTES = 16 * 1024 * 1024
_HEADER_LINE_RE = re.compile(rb"^[A-Za-z0-9-]+:\s*[^\r\n]+$")


class MCPProtocolError(HostAcceptanceError):
    """Raised when an MCP server violates stdio framing or leaks non-RPC stdout bytes."""


class MCPWireSession:
    """Strict byte-0 MCP stdio client supporting `Content-Length` and JSONL framings."""

    def __init__(self, spec: MCPServerSpec) -> None:
        self.spec = spec
        if "/" in spec.command or "\\" in spec.command:
            cmd_path = Path(spec.command)
            if not cmd_path.is_file() or is_windows_store_stub(cmd_path):
                raise FileNotFoundError(f"MCP command unavailable or stub: {spec.command}")
            resolved = str(cmd_path)
        else:
            found = which_native(spec.command, path=spec.env.get("PATH"))
            if not found:
                raise FileNotFoundError(f"MCP command {spec.command!r} not found on isolated PATH")
            resolved = found
        self.proc = subprocess.Popen(
            [resolved, *spec.args],
            cwd=str(spec.cwd),
            env=dict(spec.env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **subprocess_window_kwargs(),
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None and self.proc.stderr is not None
        self._writer, self._reader = PipeWriter(self.proc.stdin), PipeReader(self.proc.stdout)
        self._buf, self._offset, self._next_id = bytearray(), 0, 1
        self._stderr_tail, self._stderr_lock = bytearray(), threading.Lock()
        threading.Thread(target=self._drain_stderr, args=(self.proc.stderr,), daemon=True).start()

    def _drain_stderr(self, stream: Any) -> None:
        fd = stream.fileno()
        while True:
            try:
                chunk = os.read(fd, 16384)
            except TimeoutError:
                raise
            except (OSError, ValueError):
                return
            if not chunk:
                return
            with self._stderr_lock:
                self._stderr_tail.extend(chunk)
                if len(self._stderr_tail) > 16384:
                    del self._stderr_tail[:-16384]

    def stderr_tail(self) -> str:
        with self._stderr_lock:
            return bytes(self._stderr_tail).decode("utf-8", errors="replace").strip()[-800:]

    def _fill(self, deadline: float) -> bool:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for MCP stdout on {self.spec.name}; stderr={self.stderr_tail()}")
        timed_out, chunk = self._reader.read_chunk(rem)
        if timed_out:
            raise TimeoutError(f"Timed out reading MCP stdout on {self.spec.name}; stderr={self.stderr_tail()}")
        if not chunk:
            return False
        self._buf.extend(chunk)
        return True

    def read_message(self, deadline: float) -> tuple[dict[str, Any], str]:
        prefix = b"content-length:"
        while True:
            if not self._buf and not self._fill(deadline):
                raise MCPProtocolError(f"EOF before JSON-RPC reply on {self.spec.name} (rc={self.proc.poll()}): {self.stderr_tail()}")
            lead = bytes(self._buf[: len(prefix)]).lower()
            if len(self._buf) < len(prefix) and prefix.startswith(lead):
                if not self._fill(deadline):
                    raise MCPProtocolError(f"Truncated leading bytes on {self.spec.name}: {bytes(self._buf)!r}")
                continue
            if lead == prefix:
                sep_pos, sep_len = self._buf.find(b"\r\n\r\n"), 4
                if sep_pos < 0:
                    sep_pos, sep_len = self._buf.find(b"\n\n"), 2
                if sep_pos < 0:
                    if len(self._buf) > 8192 or not self._fill(deadline):
                        raise MCPProtocolError(f"Malformed/incomplete MCP header on {self.spec.name}")
                    continue
                if sep_pos > 8192:
                    raise MCPProtocolError(f"Header too large on {self.spec.name}")
                clen: int | None = None
                for hline in bytes(self._buf[:sep_pos]).split(b"\n"):
                    clean = hline.rstrip(b"\r")
                    if not _HEADER_LINE_RE.match(clean):
                        raise MCPProtocolError(f"Malformed MCP header on {self.spec.name}: {clean!r}")
                    k, _, v = clean.partition(b":")
                    if k.strip().lower() == b"content-length":
                        if clen is not None or not v.strip().isdigit() or len(v.strip()) > 8:
                            raise MCPProtocolError(f"Invalid Content-Length on {self.spec.name}")
                        clen = int(v.strip())
                        if clen > _MAX_FRAME_BYTES:
                            raise MCPProtocolError(f"Frame too large on {self.spec.name}")
                if clen is None or clen < 0:
                    raise MCPProtocolError(f"Missing Content-Length on {self.spec.name}")
                total = sep_pos + sep_len + clen
                while len(self._buf) < total:
                    if not self._fill(deadline):
                        raise MCPProtocolError(f"EOF inside Content-Length body on {self.spec.name}")
                body = bytes(self._buf[sep_pos + sep_len : total])
                del self._buf[:total]
                self._offset += total
                return self._parse_rpc_object(body, "content-length")

            if self._buf[0:1] == b"{":
                while (nl := self._buf.find(b"\n")) < 0:
                    if len(self._buf) > _MAX_FRAME_BYTES:
                        raise MCPProtocolError(f"Frame too large on {self.spec.name}")
                    if not self._fill(deadline):
                        raise MCPProtocolError(f"Unterminated JSON line on {self.spec.name}: {bytes(self._buf[:200])!r}")
                if nl > _MAX_FRAME_BYTES:
                    raise MCPProtocolError(f"Frame too large on {self.spec.name}")
                line = bytes(self._buf[:nl]).rstrip(b"\r")
                del self._buf[: nl + 1]
                self._offset += nl + 1
                return self._parse_rpc_object(line, "jsonl")

            raise MCPProtocolError(f"Stray non-protocol stdout bytes at offset {self._offset} on {self.spec.name}: {bytes(self._buf[:200])!r}")

    def _parse_rpc_object(self, raw: bytes, framing: str) -> tuple[dict[str, Any], str]:
        if raw.startswith(b"\xef\xbb\xbf"):
            raise MCPProtocolError(f"UTF-8 BOM leaked onto MCP stdout on {self.spec.name}")
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise MCPProtocolError(f"Invalid JSON on {self.spec.name} stdout: {raw[:200]!r}") from exc
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise MCPProtocolError(f"Non-JSON-RPC object leaked onto {self.spec.name} stdout: {raw[:200]!r}")
        return msg, framing

    def _send(self, payload: dict[str, Any], deadline: float, framing: str) -> None:
        enc = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        frame = f"Content-Length: {len(enc)}\r\n\r\n".encode("ascii") + enc if framing == "content-length" else enc + b"\n"
        try:
            self._writer.write_frame(frame, deadline, timeout_message=f"Timed out writing MCP frame to {self.spec.name}")
        except TimeoutError:
            raise
        except OSError as exc:
            if self._buf or self.proc.poll() is not None:
                return
            raise MCPProtocolError(f"MCP stdin closed unexpectedly on {self.spec.name}: {exc}") from exc

    def request(self, method: str, params: Mapping[str, Any] | None, deadline: float, *, framing: str = "content-length") -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = dict(params)
        self._send(msg, deadline, framing)
        while True:
            reply, reply_framing = self.read_message(deadline)
            if reply_framing != framing:
                raise MCPProtocolError(f"Framing mismatch on {self.spec.name}: expected {framing}, got {reply_framing}")
            if "id" not in reply and isinstance(reply.get("method"), str) and not {"error", "result"} & reply.keys():
                continue
            if type(reply.get("id")) is not int or reply["id"] != req_id or "method" in reply:
                raise MCPProtocolError(f"Unexpected response ID from {self.spec.name}.{method}")
            if "error" in reply:
                raise MCPProtocolError(f"RPC error from {self.spec.name}.{method}: {reply['error']}")
            res = reply.get("result")
            if not isinstance(res, dict):
                raise MCPProtocolError(f"Malformed result from {self.spec.name}.{method}: {reply}")
            return res

    def initialize(self, deadline: float) -> dict[str, Any]:
        res = self.request(
            "initialize",
            {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "mindie-host-accept", "version": "0.4.24"}},
            deadline,
            framing="content-length",
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, deadline, "content-length")
        self.request("ping", {}, deadline, framing="jsonl")
        return res

    def list_tools(self, deadline: float) -> list[dict[str, Any]]:
        listing = self.request("tools/list", {}, deadline)
        if listing.get("nextCursor") is not None:
            raise MCPProtocolError(f"{self.spec.name} has an unverified tool page")
        tools = listing.get("tools")
        if not isinstance(tools, list) or any(
            not isinstance(tool, dict) or not isinstance(tool.get("name"), str) for tool in tools
        ):
            raise MCPProtocolError(f"{self.spec.name} tools/list returned an invalid catalog")
        return tools

    def call_tool(self, name: str, arguments: Mapping[str, Any], deadline: float) -> dict[str, Any]:
        return self.request("tools/call", {"name": name, "arguments": dict(arguments)}, deadline)

    def close(self) -> None:
        self._writer.close()
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except TimeoutError:
                raise
            except OSError:
                pass
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                    **subprocess_window_kwargs(),
                )
            self.proc.kill()
            self.proc.wait(timeout=2.0)
