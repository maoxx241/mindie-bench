"""Preflight MCP server readiness probe and deterministic process-group teardown.

[Role]
Verifies that every configured MCP server (`remote-dev`, `knowledge`, etc.) initializes
and exposes its required tool schema over stdio before the foreground agent is launched.

[Invariants]
- Every probed server must answer `initialize` and `tools/list` without pagination (`nextCursor`)
  and include all declared `required_tools` (or default component capabilities).
- Primary catalog/protocol failures are never masked by subsequent shutdown errors; shutdown
  exceptions are attached via `BaseException.add_note`.

[Timeouts & Locks]
- RPC read budget: `45.0s`. All knowledge reads share one budget including continuations.
- Graceful EOF drain (`close_probe`): `_STEP_TIMEOUT_SECONDS` (default `15.0s`), followed by
  `SIGTERM` -> `2.0s` -> `SIGKILL` -> `5.0s` on the owned process group.

[Side-Effect Policy]
- Runs each MCP probe in an isolated session (`start_new_session=True`) bound to an `owner.py`
  lifetime pipe (`owner_fd`) so no orphan MCP processes survive preflight before foreground starts.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable
from itertools import count

from mindie_bench import __version__
from mindie_bench.evaluation.unified_knowledge import (
    UNIFIED_TOOLS,
    unified_page,
    unified_preview,
    unified_result,
)
from mindie_bench.io import digest
from mindie_bench.remote_tools import EXECUTION, REMOTE_SURFACES
from mindie_bench.runner.host_platform import PipeReader, subprocess_window_kwargs
from mindie_bench.runner.sandbox import native_command
from mindie_bench.runner.termination import spawn_owned_popen, terminate_process_group

_STEP_TIMEOUT_SECONDS = float(os.environ.get("MINDIE_BENCH_MCP_PROBE_TIMEOUT_SECONDS", "15.0"))
_READ_TIMEOUT_SECONDS = 45.0
_MAX_EXPLAIN_CALLS = 16


def supports_default_capability(component: str, available) -> bool:
    names = set(available)
    if component == "knowledge":
        return names == UNIFIED_TOOLS
    return (
        component == "remote-dev" and bool(EXECUTION & names)
        and any(names <= allowed for allowed in REMOTE_SURFACES.values())
    )


def _snapshot(receipt: dict) -> str | None:
    usage = receipt.get("usage")
    return usage.get("snapshot_digest") if isinstance(usage, dict) else None


def probe_explanation(
    nav: dict, ref: str, request: Callable[[dict], dict], deadline: float
) -> tuple[dict, dict]:
    """Repeat the same pinned request on this session while whole prerequisites arrive."""
    seen: set[str] = set()
    snapshot = _snapshot(nav)
    for _ in range(_MAX_EXPLAIN_CALLS):
        if time.monotonic() >= deadline:
            raise TimeoutError("kb_explain preflight budget exhausted")
        reply = request({"refs": [ref], "intent": "reference"})
        if time.monotonic() >= deadline:
            raise TimeoutError("kb_explain preflight budget exhausted")
        page = unified_page("kb_explain", reply)
        data = page or unified_result("kb_explain", reply)
        if not seen and page is None:
            # An initial spill still proves only that the pinned identity was visible.
            data = data or unified_preview("kb_explain", reply)
            if data is None:
                raise ValueError("invalid or failed kb_explain receipt during zero-model preflight")
            if snapshot is not None and _snapshot(data) not in (None, snapshot):
                raise ValueError("kb_explain changed its navigation snapshot")
            return data, reply
        # A compact navigation card has no usage. The first verified page binds the session.
        if snapshot is None and page is not None:
            snapshot = _snapshot(page)
        if not data or not nav["cards"] or not snapshot or _snapshot(data) != snapshot:
            raise ValueError("kb_explain continuation lost its snapshot")
        hits = data.get("known_ref_hits")
        if (
            data.get("intent") != "reference" or data["ready_to_apply"] is not False
            or data.get("unresolved") or not isinstance(hits, list)
            or not all(isinstance(hit, str) for hit in hits) or sorted(hits) != sorted(seen)
        ):
            raise ValueError("kb_explain continuation changed intent or prior deliveries")
        counts = tuple(data.get(key) for key in ("matched_count", "admitted_count", "omitted_count"))
        expected = (1, 0, 1) if page else (1, 1, 0)
        if counts != expected or any(type(n) is not int for n in counts):
            raise ValueError("kb_explain continuation has inconsistent admission counts")
        dependencies = [row["ref"] for row in data.get("requires", [])]
        if ref in dependencies or seen.intersection(dependencies) or len(set(dependencies)) != len(dependencies):
            raise ValueError("kb_explain repeated or substituted a prerequisite")
        if page is None:
            if (
                [row["ref"] for row in data["units"]] != [ref]
                or data.get("budget_met") is not True or data.get("budget_excluded")
            ):
                raise ValueError("kb_explain continuation did not deliver the selected revision")
            return data, reply
        if page["units"] or page["budget_excluded"] != [ref] or not dependencies:
            raise ValueError("kb_explain prerequisite page did not advance the selected revision")
        seen.update(dependencies)
    raise ValueError("kb_explain preflight page limit exceeded")


def _probe_unified(tools, conditions, send, response, *, deadline=None):
    """Exercise both v3 read tools without granting the foreground any private paths."""
    missing = UNIFIED_TOOLS - tools.keys()
    if missing:
        raise ValueError(f"unified knowledge server lacks required tools: {sorted(missing)}")

    if tools.keys() != UNIFIED_TOOLS:
        raise ValueError("unified knowledge server exposes unexpected tools")

    identities = count(3)  # initialize and tools/list used 1 and 2 on this wire.
    if deadline is None:
        deadline = time.monotonic() + _READ_TIMEOUT_SECONDS

    def call(tool, arguments):
        schema = tools[tool].get("inputSchema")
        if (
            not isinstance(schema, dict) or schema.get("type") != "object"
            or schema.get("additionalProperties") is not False
        ):
            raise ValueError(f"invalid {tool} input schema")
        props = schema.get("properties")
        required = schema.get("required")
        principal = "query" if tool == "kb_query" else "refs"
        if (
            not isinstance(props, dict)
            or not arguments.keys() <= props.keys()
            or not isinstance(required, list)
            or principal not in required
            or any(key not in arguments for key in required)
            or any(not isinstance(props[key], dict) for key in arguments)
        ):
            raise ValueError(f"missing required {tool} SDK arguments")
        if tool == "kb_query":
            valid = (
                props["query"].get("type") == "string"
                and props["navigation_only"].get("type") == "boolean"
                and props["conditions"].get("type", "object") == "object"
            )
        else:
            refs = props["refs"]
            valid = (
                refs.get("type") == "array"
                and refs.get("items") == {"type": "string"}
                and refs.get("minItems") == 1
                and isinstance(props["intent"].get("enum"), list)
                and "reference" in props["intent"]["enum"]
            )
        if not valid:
            raise ValueError(f"invalid {tool} SDK argument types")
        identity = next(identities)
        send(
            dict(
                jsonrpc="2.0",
                id=identity,
                method="tools/call",
                params=dict(name=tool, arguments=arguments),
            )
        )
        return response(identity)

    def receipt(tool, result, data):
        return dict(
            tool=tool, response_sha256=digest(result), status="completed",
            delivery="preview" if data.get("delivery") == "preview" else "complete",
        )

    query = call(
        "kb_query", dict(query="benchmark readiness", conditions=conditions, navigation_only=True)
    )
    nav = unified_result("kb_query", query) or unified_preview("kb_query", query)
    if nav is None:
        raise ValueError("invalid or failed kb_query receipt during zero-model preflight")
    read = receipt("kb_query", query, nav)
    # An empty hit list is valid. Exercise the SDK's unresolved-reference response
    # without assuming a specific private corpus unit is installed.
    cards = nav["cards"]
    ref = cards[0]["ref"] if cards else "mindie://bench/readiness/unit-bench-readiness@1"
    body, reply = probe_explanation(nav, ref, lambda args: call("kb_explain", args), deadline)
    explanation = receipt("kb_explain", reply, body)
    resolved = [unit["ref"] for unit in body["units"]] == [ref]
    loaded = resolved and explanation["delivery"] == "complete"
    if not resolved and (
        cards
        or body["units"]
        or not any(
            isinstance(row, dict) and row.get("ref") == ref and row.get("error_code") == "not_found"
            for row in body.get("unresolved", [])
        )
    ):
        raise ValueError("kb_explain preflight did not resolve the requested reference")
    return dict(read_probe=dict(read, cards=len(cards)), explain_probe=dict(explanation, loaded=loaded))


def close_probe(process, timeout: float | None = None, *, reader: PipeReader | None = None):
    """EOF lets a stdio relay close its independently owned backend session."""
    failure: BaseException | None = None
    budget = _STEP_TIMEOUT_SECONDS if timeout is None else timeout

    def record_cleanup(exc: BaseException, label: str) -> None:
        nonlocal failure
        if failure is None:
            failure = exc
        else:
            failure.add_note(f"MCP preflight {label} also failed: {exc}")

    try:
        if reader is None:
            process.communicate(timeout=budget)
        else:
            deadline = time.monotonic() + budget
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(process.args, budget)
                timed_out, chunk = reader.read_chunk(remaining)
                if timed_out:
                    raise subprocess.TimeoutExpired(process.args, budget)
                if not chunk:
                    break
            process.wait(timeout=max(0.05, deadline - time.monotonic()))
        if process.returncode:
            raise RuntimeError(f"MCP preflight exited with code {process.returncode}")
    except BaseException as error:
        failure = error
    finally:
        try:
            terminate_process_group(process, term_wait=2, kill_wait=5)
        except BaseException as cleanup:
            record_cleanup(cleanup, "forced cleanup")
        try:
            if reader is None:
                process.communicate(timeout=5)
            else:
                process.wait(timeout=5)
        except BaseException as cleanup:
            record_cleanup(cleanup, "forced cleanup")
        for stream in (process.stdin, process.stdout):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except BaseException as cleanup:
                    record_cleanup(cleanup, "pipe close")
    if failure is not None:
        raise failure


def probe_servers(profile, group_config, read_paths, trial_dir, gateway):
    observed = {}
    if not group_config:
        return observed
    configured = json.loads((profile.root / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    for name, spec in group_config.mcp_servers.items():
        server = configured[name]
        command = native_command(
            [server["command"], *server["args"]],
            read=read_paths,
            write=[profile.root],
            cwd=profile.root,
            policy_path=trial_dir / f"mcp-{name}.sb",
            gateway_port=gateway.port,
            gateway_socket=gateway.unix_socket,
        )
        close_owner = lambda: None  # noqa: E731
        process = None
        reader = None
        failure = None
        with (trial_dir / f"mcp-{name}.stderr").open("xb") as stderr:
            try:
                process, close_owner = spawn_owned_popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    env=dict(profile.env, **server["env"]),
                    cwd=profile.root,
                    bufsize=0,
                    **subprocess_window_kwargs(),
                )
                reader = PipeReader(process.stdout)
                buffer = b""

                def send(value):
                    process.stdin.write((json.dumps(value) + "\n").encode())
                    process.stdin.flush()

                def response(identity, deadline=None):
                    nonlocal buffer
                    if deadline is None:
                        deadline = time.monotonic() + _READ_TIMEOUT_SECONDS
                    while time.monotonic() < deadline:
                        while b"\n" not in buffer:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise TimeoutError(f"required MCP component {name} did not answer")
                            timed_out, chunk = reader.read_chunk(remaining)
                            if timed_out:
                                raise TimeoutError(f"required MCP component {name} did not answer")
                            if not chunk:
                                raise RuntimeError(f"required MCP component {name} exited")
                            buffer += chunk
                            if len(buffer) > 4 * 1024 * 1024:
                                raise ValueError("MCP initialization output exceeds bound")
                        line, buffer = buffer.split(b"\n", 1)
                        message = json.loads(line)
                        if message.get("id") == identity:
                            if "error" in message:
                                raise RuntimeError(f"required MCP component {name}: {message['error']}")
                            return message["result"]
                    raise TimeoutError(f"required MCP component {name} timed out")

                send(
                    dict(
                        jsonrpc="2.0",
                        id=1,
                        method="initialize",
                        params=dict(
                            protocolVersion="2024-11-05",
                            capabilities={},
                            clientInfo=dict(name="mindie-bench-preflight", version=__version__),
                        ),
                    )
                )
                initialized = response(1)
                send(dict(jsonrpc="2.0", method="notifications/initialized"))
                send(dict(jsonrpc="2.0", id=2, method="tools/list", params={}))
                catalog = response(2)
                if catalog.get("nextCursor"):
                    raise ValueError(
                        "required MCP catalog is paginated; configure the exact component adapter"
                    )
                tools = {tool["name"]: tool for tool in catalog["tools"]}
                if len(tools) != len(catalog["tools"]):
                    raise ValueError(f"MCP server {name} returned duplicate tool names")
                group = profile.fingerprint["group"]
                required = set(spec.required_tools)
                unified = spec.component == "knowledge"
                if not unified or group == "G1":
                    leaked = sorted(tool for tool in tools if tool.startswith("kb_"))
                    if leaked:
                        raise ValueError(f"{group} MCP server {name} exposes knowledge tools: {leaked}")
                if not unified and not supports_default_capability(spec.component, tools):
                    raise ValueError(f"MCP server {name} lacks its declared {spec.component} capability")
                if not unified and profile.fingerprint.get("sdk_bound"):
                    host = profile.fingerprint["harness"]
                    if tools.keys() != REMOTE_SURFACES.get(host):
                        raise ValueError(f"MCP server {name} does not match {host}'s remote surface")
                if not required <= tools.keys():
                    raise ValueError(
                        f"MCP server {name} lacks required tools: {sorted(required - tools.keys())}"
                    )
                observed[name] = dict(
                    server_info=initialized.get("serverInfo"),
                    tool_names=sorted(tools),
                    tool_schema_sha256=digest(catalog),
                )
                if unified:
                    deadline = time.monotonic() + _READ_TIMEOUT_SECONDS
                    observed[name].update(
                        _probe_unified(
                            tools, profile.fingerprint["knowledge_conditions"], send,
                            lambda identity: response(identity, deadline), deadline=deadline,
                        )
                    )
            except BaseException as error:
                failure = error
                raise
            finally:
                try:
                    if process:
                        close_probe(process, reader=reader)
                except BaseException as cleanup:
                    if failure is None:
                        raise
                    failure.add_note(f"MCP preflight shutdown also failed: {cleanup}")
                finally:
                    close_owner()
    return observed
