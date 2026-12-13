"""Exercise the real SDK's pure result adapters. No SSH, device, model or host state."""

import json
import os
from dataclasses import asdict

import pytest

from mindie_bench.models import ToolCall, Trajectory
from mindie_bench.scorer.target_access import target_access_observations
from mindie_bench.scorer.tool_observations import (
    observe_codex_result,
    summarize_tool_observations,
)


@pytest.mark.parametrize("host,exec_name,poll_name,exec_args,job_arg,action", [
    ("canonical", "remote_bash", "remote_job", "command", "job_id", "action"),
    ("codex", "remote_exec_command", "remote_write_stdin", "cmd", "session_id", "action"),
    ("agy", "remote_run_command", "remote_manage_task", "CommandLine", "TaskId", "Action"),
    ("claude_wb", "remote_Bash", "remote_Task", "command", "task_id", "action"),
    ("kimi", "remote_Bash", "remote_Task", "command", "task_id", "action"),
])
def test_sdk_exec_and_same_scope_confirmation(
    host, exec_name, poll_name, exec_args, job_arg, action, monkeypatch
):
    root = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not root:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a local MindIE-Agent checkout")
    monkeypatch.syspath_prepend(root)
    from mindie_agent.core.api import EffectState, OutcomeState, ToolResult
    from mindie_agent.mcp.adapters import get_adapter
    from mindie_agent.mcp.api import RemoteJobResult
    from mindie_agent.mcp.remote_results import finish_remote_bash
    from mindie_agent.remote.ops_exec import _parse_output_chunk

    adapter = get_adapter(host)
    target = "fixture:22:bench:container"

    def recorded(identity, name, args, result):
        call = ToolCall(id=identity, name=name, component="remote-dev", arguments=args, turn=1)
        call.result_observation = observe_codex_result(
            dict(type="mcp_tool_call", status="completed", result=result), call
        )
        return call

    cmd = {exec_args: "sed -i 's/a/b/' target.py"}
    op = adapter.adapt_in(exec_name, cmd)
    payload = dict(
        mode="background", job_id="job-1", state="running", target_key=target,
        stdout="", stderr="", exit_code=None,
    )
    result = finish_remote_bash(
        op, ToolResult(outcome=OutcomeState.SUCCEEDED, op_id="op_run", payload=payload,
                       effect_state=EffectState.COMPLETED), pool=None, cancel_token=None,
    )
    submitted = recorded("submitted", exec_name, cmd, adapter.adapt_out(op, result))
    assert submitted.result_observation.classification == "pending"

    def poll(kind, **fields):
        args = {action: kind}
        if kind != "list":
            args[job_arg] = "job-1"
        request = adapter.adapt_in(poll_name, args)
        reply = adapter.adapt_out(request, RemoteJobResult(op_id="op_read", action=kind, payload=fields))
        return recorded(kind, poll_name, args, reply)

    def edit_with(call):
        rows, _ = target_access_observations(Trajectory(calls=[submitted, call]), ["target.py"])
        return rows[0]["call_outcome"]

    status = poll("status", job_id="job-1", target_key=target, state="completed", exit_code=0)
    assert edit_with(status) == "success"
    assert edit_with(poll("status", job_id="job-1", target_key="different", state="completed", exit_code=0)) == "unknown"
    listed = poll("list", jobs=[{"job_id": "job-1", "state": "completed", "exit_code": 0}],
                  count=1, truncated=False)
    assert listed.result_observation.operation_kind == "observation"
    assert listed.result_observation.job_id is None and edit_with(listed) == "unknown"

    chunk = _parse_output_chunk(dict(payload, stdout="PRIVATE", state="completed", exit_code=0))
    output = poll("output", **asdict(chunk))
    assert output.result_observation.classification == "business_success"
    assert output.result_observation.target_id is None and edit_with(output) == "unknown"
    summary = summarize_tool_observations([submitted, status, listed, output])
    assert summary["job_terminal_counts"] == {"business_success": 1}
    assert summary["unscoped_job_observation_count"] == 1
    assert "PRIVATE" not in json.dumps(summary)

    failed = adapter.adapt_error(exec_name, ValueError("invalid"), op=op, op_id="op_error")
    error = recorded("error", exec_name, cmd, failed).result_observation
    assert error.classification in {"component_error", "unknown"} and error.exit_code is None
