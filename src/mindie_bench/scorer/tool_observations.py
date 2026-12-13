# [Role] Classifies tool results and remote errors into business versus infrastructure outcomes.
# [Invariants] Fail closed: missing or uncertain evidence is never reported as success.
# [Timeouts & Locks] Callers bound external waits; no unbounded process or lock wait is owned here.
# [Side-Effect Policy] Writes only explicitly owned artifacts; no network or host user-directory mutation.

"""Normalize explicit tool receipts without interpreting command output as a verdict."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean

from mindie_bench.evaluation.strategy_adoption import (
    project_explain_refs,
    tool_name,
)
from mindie_bench.evaluation.unified_knowledge import (
    UNIFIED_TOOLS,
    unified_page,
    unified_preview,
    unified_result,
)
from mindie_bench.models import ToolCall, ToolResultObservation
from mindie_bench.remote_tools import (
    EXECUTION,
    JOB_FOR_EXECUTION,
    JOB_IDS,
    REMOTE_FILES,
    job_action,
    job_argument_identity,
)

SCHEMA = "mindie-bench-tool-observation/1"
# Normalization contract. The SDK's remote content/text body has no schema tag.
REMOTE_SCHEMA = "mindie-bench-remote-mcp/1"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}\Z")
_PENDING = {"prepared", "running", "stopping"}
_TERMINAL = {"failed", "killed", "completed"}
_UNKNOWN = {"unknown", "stale"}
_DOMAINS = {
    "connection_unavailable": "transport",
    "rpc_disconnected": "transport",
    "rpc_send": "transport",
    "transport": "transport",
    "command_protocol": "protocol",
    "protocol": "protocol",
    "configuration": "component",
    "connection_capacity": "component",
    "process_start": "component",
    "worker_capacity": "component",
    "remote_worker": "component",
    "internal": "component",
    "internal_exception": "component",
    "validation": "component",
    "caller": "component",
    "permission": "component",
    "local_recording": "component",
    "cleanup": "component",
}


def _label(value, limit=96):
    return value if isinstance(value, str) and len(value) <= limit and _LABEL.fullmatch(value) else None


def _dict(value):
    return value if isinstance(value, dict) else {}


def operation_kind(call: ToolCall) -> str:
    name = tool_name(call.name)
    if name in EXECUTION or name.lower() in {"bash", "exec_command", "shell"}:
        return "execution"
    if name in JOB_IDS:
        action = job_action(name, call.arguments)
        if action in ("status", "output", "list"):
            return "observation"
        if action in ("stdin", "stop"):
            return "control"
        return "other"
    if call.component == "knowledge" and name in UNIFIED_TOOLS:
        return "knowledge"
    if name in REMOTE_FILES or name in {"Read", "Edit", "Grep"}:
        return "file"
    return "other"


def _sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _number(value):
    return value if type(value) in {int, float} and math.isfinite(value) and value >= 0 else None


def _remote_body(envelope: dict) -> dict | None:
    """Accept exactly the SDK text part, optionally following a read-only image."""
    parts = envelope.get("content")
    if not isinstance(parts, list) or not 1 <= len(parts) <= 2:
        return None
    if len(parts) == 2 and _dict(parts[0]).get("type") != "image":
        return None
    last = _dict(parts[-1])
    text = last.get("text")
    if last.get("type") != "text" or not isinstance(text, str) or len(text) > 1024**2:
        return None
    try:
        body = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


def _protocol_error(observed, reason="invalid_remote_receipt"):
    observed.classification = "protocol_error"
    observed.error_domain = "protocol"
    observed.classification_reason = reason
    return observed


def _file_receipt(name, body, image):
    if name in {"remote_read", "remote_Read", "remote_read_file"}:
        if not isinstance(body.get("path"), str):
            return False
        if image:
            return body.get("kind") == "image"
        return isinstance(body.get("content"), str) and type(body.get("truncated")) is bool
    if name in {"remote_edit", "remote_Edit", "remote_edit_file",
                "remote_write", "remote_Write", "remote_write_file"}:
        key = "replacements" if "edit" in name.lower() else "bytes_written"
        return (
            isinstance(body.get("path"), str) and type(body.get(key)) is int and body[key] >= 0
            and "sha256" in body and (body["sha256"] is None or isinstance(body["sha256"], str))
        )
    if name in {"remote_apply_patch", "remote_ApplyPatch"}:
        return isinstance(body.get("files_changed"), list)
    if name in {"remote_glob", "remote_Glob", "remote_find_by_name"}:
        return isinstance(body.get("matches"), list) and type(body.get("total_matched")) is int
    if name in {"remote_grep", "remote_Grep", "remote_grep_search"}:
        key = {"content": "matches", "files": "files", "count": "counts"}.get(_label(body.get("output_mode")))
        return key is not None and isinstance(body.get(key), list) and type(body.get("total_matches")) is int
    return name in {"remote_ls", "remote_Ls", "remote_list_dir"} and isinstance(body.get("entries"), list) and type(body.get("count")) is int


def _observe_remote(observed, call, envelope, rpc_error):
    name = tool_name(call.name)
    if type(rpc_error.get("code")) is int and rpc_error["code"] in {-32700, -32600, -32601, -32602, -32603}:
        return _protocol_error(observed, "jsonrpc_protocol_error")
    body = _remote_body(envelope)
    structured = [envelope[k] for k in ("structured_content", "structuredContent") if envelope.get(k) is not None]
    if any(not isinstance(item, dict) or item != body for item in structured):
        return _protocol_error(observed, "invalid_structured_result")
    if body is None:
        return observed
    if (
        ("is_error" in envelope and "isError" in envelope and envelope["is_error"] is not envelope["isError"])
        or (observed.mcp_is_error is None and any(k in envelope for k in ("isError", "is_error")))
        or ("schema_version" in body or "error_details" in body or "remote_status" in body or "job" in body)
    ):
        return _protocol_error(observed)
    observed.invocation_id = _label(body.get("op_id"), 256)
    observed.remote_outcome = _label(body.get("outcome"))
    observed.submission_state = _label(body.get("submission_state"))
    effect = _label(body.get("effect_state"))
    if observed.mcp_is_error is True or "error_code" in body:
        observed.error_category = _label(body.get("error_code"))
        observed.error_domain = _DOMAINS.get(observed.error_category)
        if observed.submission_state == "uncertain" or effect == "unknown" or observed.remote_outcome == "unknown":
            observed.classification = "unknown"
            observed.classification_reason = "explicit_remote_uncertainty"
        elif observed.error_domain:
            observed.classification = observed.error_domain + "_error"
            observed.classification_reason = "explicit_error_code"
        elif observed.error_category and observed.mcp_is_error is True:
            observed.classification = "component_error"
            observed.error_domain = "component"
            observed.classification_reason = "remote_tool_error"
        return observed
    if rpc_error or observed.native_status in ("failed", "error") or call.is_error is True:
        return observed
    if (
        (observed.mcp_is_error is not False and observed.native_status != "completed")
        or not observed.invocation_id or not observed.invocation_id.startswith("op_")
        or effect not in ("completed", "unknown") or "error" in body
        or "outcome" in body
        or (len(envelope["content"]) == 2 and name not in {"remote_read", "remote_Read", "remote_read_file"})
    ):
        return _protocol_error(observed)
    observed.result_schema = REMOTE_SCHEMA
    action = job_action(name, call.arguments)
    if name in JOB_IDS and (action is None or action != body.get("action")):
        return _protocol_error(observed, "mismatched_remote_action")
    if (
        observed.submission_state in ("uncertain", "in_flight")
        or body.get("receipt_unconfirmed", False) is not False or body.get("receipt_warning")
        or body.get("degraded", False) is not False
        or (effect == "unknown" and name not in EXECUTION)
    ):
        observed.classification = "unknown"
        observed.classification_reason = "explicit_remote_uncertainty"
        return observed
    if name in REMOTE_FILES or action in ("list", "stdin"):
        if action == "list":
            valid = (
                isinstance(body.get("jobs"), list) and type(body.get("count")) is int
                and body["count"] >= 0 and type(body.get("truncated")) is bool
            )
        elif action == "stdin":
            valid = type(body.get("written_chars")) is int and type(body.get("eof_deferred")) is bool and type(body.get("buffered_bytes")) is int
        else:
            valid = _file_receipt(name, body, len(envelope["content"]) == 2)
        if not valid:
            return _protocol_error(observed)
        observed.classification = "success"
        observed.classification_reason = "explicit_component_success"
        return observed
    key = JOB_IDS.get(JOB_FOR_EXECUTION.get(name, name))
    if not key or {k for k in JOB_IDS.values() if k in body} != {key}:
        return _protocol_error(observed, "invalid_job_identity")
    observed.job_id = _label(body.get(key), 256)
    observed.target_id = _label(body.get("target_key"), 256)
    state = observed.remote_status = _label(body.get("state"))
    code = body.get("exit_code")
    if not observed.job_id or (name in JOB_IDS and job_argument_identity(name, call.arguments) != observed.job_id):
        return _protocol_error(observed, "conflicting_job_argument_identity")
    if state not in _PENDING | _TERMINAL | _UNKNOWN or (code is not None and type(code) is not int):
        return _protocol_error(observed)
    if name in EXECUTION or action == "output":
        if (
            not isinstance(body.get("stdout"), str) or not isinstance(body.get("stderr"), str)
            or type(body.get("truncated")) is not bool
            or (action == "output" and (type(body.get("cursor")) is not int or type(body.get("eof")) is not bool))
        ):
            return _protocol_error(observed)
    observed.exit_code = code
    if (
        state in _UNKNOWN or (effect == "unknown" and state not in _PENDING)
        or body.get("drained_clean") is False
    ):
        observed.classification = "unknown"
        observed.classification_reason = "explicit_remote_uncertainty"
        return observed
    if name in EXECUTION:
        expected = "running" if state in _PENDING else "killed" if state == "killed" else "completed"
        if body.get("timed_out") is True:
            expected = "timed_out"
        if (
            body.get("mode") not in ("background", "fast_done")
            or (state in _PENDING and body["mode"] != "background")
            or body.get("status") != expected
        ):
            return _protocol_error(observed)
    if action == "stop":
        observed.classification = "success"
        observed.classification_reason = "explicit_control_acknowledgement"
    elif state in _PENDING and code is None:
        observed.classification = "pending"
        observed.classification_reason = "explicit_remote_job_pending"
    elif state in _TERMINAL and code is not None:
        if (code == 0) != (state == "completed") or (code == 0 and body.get("timed_out") is True):
            return _protocol_error(observed, "conflicting_exit_codes")
        observed.classification = "business_failure" if code else "business_success"
        observed.classification_reason = "explicit_remote_command_exit"
    elif code is not None:
        return _protocol_error(observed, "conflicting_exit_codes")
    return observed


def _observation(call, payload, *, source, native_status=None, error=None):
    observed = ToolResultObservation(
        source=source,
        classification="unclassified",
        operation_kind=operation_kind(call),
        native_status=_label(native_status),
        result_sha256=_sha({"result": payload, "error": error}),
        classification_reason="no_structured_outcome",
    )
    envelope = _dict(payload)
    bit = envelope.get("isError", envelope.get("is_error"))
    observed.mcp_is_error = bit if type(bit) is bool else None
    name = tool_name(call.name)
    if call.component == "knowledge" and name in UNIFIED_TOOLS:
        if observed.mcp_is_error is True:
            observed.classification = "component_error"
            observed.error_domain = "component"
            observed.classification_reason = "kb_call_failed"
        elif error or native_status == "failed":
            return observed
        elif (data := unified_result(name, payload)) is not None:
            observed.result_schema = data["schema"]
            observed.classification = "success"
            observed.classification_reason = "kb_receipt_completed"
            if name == "kb_explain":
                observed.knowledge_loaded_refs, observed.knowledge_refs_complete = project_explain_refs(data)
        elif (page := unified_page(name, payload)) is not None:
            observed.result_schema = page["schema"]
            observed.classification = "success"
            observed.classification_reason = "kb_page"
            observed.knowledge_loaded_refs = project_explain_refs(page)[0]
            observed.knowledge_refs_complete = False
        elif (preview := unified_preview(name, payload)) is not None:
            observed.result_schema = preview["schema"]
            observed.classification = "success"
            observed.classification_reason = "kb_preview"
            observed.knowledge_loaded_refs = []
            observed.knowledge_refs_complete = False
        elif envelope:
            observed.classification = "protocol_error"
            observed.error_domain = "protocol"
            observed.classification_reason = "invalid_kb_receipt"
        return observed
    rpc_error = _dict(error) or _dict(envelope.get("error"))
    if call.component == "remote-dev":
        if (error or envelope.get("error")) and not rpc_error:
            return observed
        return _observe_remote(observed, call, envelope, rpc_error)
    if any(envelope.get(key) is not None and not isinstance(envelope[key], dict)
           for key in ("structured_content", "structuredContent")):
        return _protocol_error(observed, "invalid_structured_result")
    details = _dict(rpc_error.get("data"))
    observed.error_category = _label(details.get("category"))
    observed.error_domain = _DOMAINS.get(observed.error_category)
    observed.submission_state = _label(details.get("submission_state"))
    if observed.submission_state == "uncertain":
        observed.classification = "unknown"
        observed.classification_reason = "explicit_submission_uncertainty"
    elif observed.error_domain:
        observed.classification = observed.error_domain + "_error"
        observed.classification_reason = "explicit_error_details"
    elif type(rpc_error.get("code")) is int and rpc_error["code"] in {
        -32700,
        -32600,
        -32601,
        -32602,
        -32603,
    }:
        observed.classification = "protocol_error"
        observed.error_domain = "protocol"
        observed.classification_reason = "jsonrpc_protocol_error"
    elif (
        call.component != "remote-dev"
        and observed.mcp_is_error is False
        and native_status != "failed"
        and not error
        and not rpc_error
        and not details
    ):
        observed.classification = "success"
        observed.classification_reason = "explicit_mcp_success"
    elif (
        call.component != "remote-dev"
        and native_status == "completed"
        and observed.mcp_is_error is not True
        and not error
        and not rpc_error
        and not details
    ):
        observed.classification = "success"
        observed.classification_reason = "explicit_native_mcp_completion"
    return observed


def observe_codex_result(item: dict, call: ToolCall) -> ToolResultObservation:
    if item["type"] in {"command_execution", "file_change"}:
        code = item.get("exit_code")
        known_code = code if type(code) is int else None
        status = item.get("status")
        classification = "unclassified"
        if item["type"] == "command_execution" and known_code is not None:
            classification = "business_failure" if known_code else "business_success"
        elif item["type"] == "file_change" and status == "completed":
            classification = "success"
        return ToolResultObservation(
            source="native_command" if item["type"] == "command_execution" else "native_file",
            classification=classification,
            operation_kind=operation_kind(call),
            native_status=_label(status),
            exit_code=known_code,
            result_sha256=_sha(item),
            classification_reason="explicit_native_exit" if known_code is not None else "native_status",
        )
    return _observation(
        call,
        item.get("result"),
        source="codex_mcp",
        native_status=item.get("status"),
        error=item.get("error"),
    )


def observe_claude_result(block: dict, call: ToolCall, attached=None) -> ToolResultObservation:
    payload = attached if isinstance(attached, dict) else block
    if call.component in {"remote-dev", "knowledge"} and isinstance(payload.get("content"), str):
        payload = {**payload, "content": [{"type": "text", "text": payload["content"]}]}
    if call.component in {"remote-dev", "knowledge"} and type(block.get("is_error")) is bool:
        payload = {**payload, "isError": block["is_error"] or payload.get("isError", False)}
    observed = _observation(call, payload, source="claude_tool_result")
    if (
        call.component is not None
        or block.get("is_error") is True
        or observed.mcp_is_error is True
        or call.name not in {"Bash", "Read", "Edit", "Write", "Grep", "Glob", "LS", "NotebookEdit"}
        or observed.classification not in {"unclassified", "success"}
        or observed.result_schema is not None
        or any(key in _dict(payload) for key in ("structuredContent", "structured_content"))
        or _dict(payload).get("error")
    ):
        return observed
    native = _dict(payload)
    state = native.get("state", native.get("status"))
    if isinstance(state, str) and state in _UNKNOWN or native.get("interrupted") is True:
        observed.classification = "unknown"
        observed.classification_reason = "explicit_native_uncertainty"
    elif isinstance(state, str) and state in _PENDING | {"pending"}:
        observed.classification = "pending"
        observed.classification_reason = "explicit_native_pending"
    else:
        codes = [native[key] for key in ("exit_code", "exitCode") if key in native]
        if codes and (any(type(code) is not int for code in codes) or len(set(codes)) > 1):
            observed.classification = "protocol_error"
            observed.error_domain = "protocol"
            observed.classification_reason = "invalid_native_exit"
        elif call.name == "Bash" and codes:
            observed.exit_code = codes[0]
            observed.classification = "business_failure" if codes[0] else "business_success"
            observed.classification_reason = "explicit_native_exit"
        elif block.get("is_error") is False:
            # Attached native output may omit the outer tool_result error bit.
            observed.classification = "success"
            observed.classification_reason = "explicit_native_tool_success"
    return observed


def _distribution(values, total):
    ordered = sorted(values)
    return {
        "sample_count": len(values),
        "missing_count": total - len(values),
        "coverage": len(values) / total if total else None,
        "mean": mean(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "p50": ordered[math.ceil(0.50 * len(ordered)) - 1] if ordered else None,
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


def summarize_tool_observations(calls: list[ToolCall]) -> dict:
    """Descriptive per-operation observations, never a service SLA or kernel benchmark."""
    observed = [call.result_observation for call in calls if call.result_observation is not None]
    attributable = [
        result
        for result in observed
        if result.error_domain or result.classification not in {"unknown", "unclassified"}
    ]
    known_non_business = sum(result.error_domain is not None for result in observed)
    grouped = defaultdict(list)
    jobs = defaultdict(list)
    unscoped = 0
    for call in calls:
        wait = tuple(
            (key, call.arguments[key])
            for key in ("yield_time_ms", "yield_ms", "timeout_ms", "wait_ms", "WaitMs")
            if key in call.arguments and _number(call.arguments[key]) is not None
        )
        grouped[(call.component, call.name, operation_kind(call), wait)].append(call)
        result = call.result_observation
        if result is not None and result.job_id is not None:
            if result.target_id is None:
                unscoped += 1
            else:
                jobs[(call.component, result.target_id, result.job_id)].append(result)
    job_counts = Counter()
    for results in jobs.values():
        exits = {
            result.exit_code
            for result in results
            if result.exit_code is not None
            and (
                result.classification in {"business_success", "business_failure"}
                or (result.operation_completed is True and result.operation_kind != "control")
            )
        }
        if (
            any(
                result.classification in {"unknown", "protocol_error"}
                or result.classification_reason == "conflicting_exit_codes"
                for result in results
            )
            or len(exits) > 1
        ):
            job_counts["unknown"] += 1
        elif exits:
            job_counts["business_failure" if next(iter(exits)) else "business_success"] += 1
        elif any(result.remote_status in _TERMINAL for result in results):
            job_counts["unclassified"] += 1
        elif any(result.classification == "pending" for result in results):
            job_counts["pending"] += 1
        else:
            job_counts["unclassified"] += 1
    latency = []
    for (component, name, kind, wait), rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        values = []
        component_values = []
        for call in rows:
            if call.started_sec is not None and call.ended_sec is not None:
                if _number(call.started_sec) is None or _number(call.ended_sec) is None:
                    raise ValueError("invalid tool timing")
                if call.ended_sec < call.started_sec:
                    raise ValueError("tool end precedes start")
                values.append(call.ended_sec - call.started_sec)
            if call.result_observation and call.result_observation.component_duration_ms is not None:
                component_values.append(call.result_observation.component_duration_ms)
        latency.append(
            {
                "component": component,
                "tool": name,
                "operation_kind": kind,
                "wait_parameters": dict(wait),
                "calls": len(rows),
                "wall_clock_sec": _distribution(values, len(rows)),
                "component_duration_ms": _distribution(component_values, len(rows)),
            }
        )
    return {
        "schema_version": SCHEMA,
        "calls": len(calls),
        "observation_count": len(observed),
        "observation_coverage": len(observed) / len(calls) if calls else None,
        "missing_observations": len(calls) - len(observed),
        "classifications": dict(Counter(result.classification for result in observed)),
        "raw_native_error_count": sum(call.is_error is True for call in calls),
        "raw_native_error_flag_coverage": (
            sum(call.is_error is not None for call in calls) / len(calls) if calls else None
        ),
        "known_non_business_error_count": known_non_business,
        "non_business_error_count": (
            known_non_business if calls and len(attributable) == len(calls) else None
        ),
        "non_business_attribution_coverage": (len(attributable) / len(calls) if calls else None),
        "execution_tool_call_count": sum(operation_kind(call) == "execution" for call in calls),
        "job_result_observation_count": sum(len(rows) for rows in jobs.values()) + unscoped,
        "unscoped_job_observation_count": unscoped,
        "distinct_jobs_observed": len(jobs),
        "job_terminal_counts": dict(job_counts),
        "latency_by_operation": latency,
        "latency_quantile_method": "nearest_rank",
        "latency_scope": (
            "Empirical tool-call wall time, grouped by tool, operation kind and explicit wait "
            "parameters; includes requested waiting and output delivery. Not a service SLA, "
            "controlled-load latency test or NPU kernel timing. Quantiles retain sample counts."
        ),
        "execution_scope": (
            "Execution tool calls are requests, not confirmed command completions or NPU "
            "tensor runs. Job terminal counts deduplicate repeated observations of the same "
            "component/target/job within this trajectory; absent result facts remain missing. "
            "Pending describes an observed reply. Responses without a target are counted as "
            "unscoped and cannot establish a distinct job or confirm a pending execution."
        ),
    }


def observe_dsh_result(event: dict, call: ToolCall) -> ToolResultObservation:
    """Normalize the DSH headless tool_result event without prose heuristics."""
    payload = event.get("result")
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = payload
        payload = parsed
    status = event.get("status")
    error = event.get("error")
    # DSH may expose the SDK's one text part as the event's result string.
    if (call.component in {"remote-dev", "knowledge"} and isinstance(event.get("result"), str)
            and isinstance(payload, dict) and "op_id" in payload and "effect_state" in payload
            and not isinstance(payload.get("content"), list)):
        payload = {"isError": status == "error" or "error_code" in payload,
                   "content": [{"type": "text", "text": event["result"]}]}
    observed = _observation(
        call,
        payload,
        source="dsh_tool_result",
        native_status=status,
        error=error,
    )
    if observed.classification == "unclassified" and status == "completed" and not error:
        if call.component is None:
            observed.classification = "success"
            observed.classification_reason = "explicit_native_tool_success"
    elif (
        observed.classification == "unclassified"
        and status == "error"
        and isinstance(payload, str)
        and payload.startswith("Error: unknown tool ")
    ):
        observed.classification = "component_error"
        observed.error_category = "caller"
        observed.error_domain = "component"
        observed.classification_reason = "explicit_unknown_tool_error"
    return observed
