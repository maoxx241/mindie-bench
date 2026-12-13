"""Exercise file, execution and asynchronous observation semantics of native remote calls."""

import pytest

from mindie_bench.models import ToolCall, ToolResultObservation, Trajectory
from mindie_bench.runner.mcp_probe import supports_default_capability
from mindie_bench.scorer.target_access import (
    _npu_test_call,
    _validation_tail,
    remote_execution,
    target_access_observations,
)
from mindie_bench.scorer.tool_observations import REMOTE_SCHEMA, operation_kind


def _call(identity, name, *, turn=1, **arguments):
    return ToolCall(
        id=identity,
        name=name,
        component="remote-dev",
        arguments=arguments,
        turn=turn,
        started_sec=0,
        ended_sec=1,
    )


@pytest.mark.tier0
def test_native_remote_file_tools_are_edits_not_reads():
    target = "vllm_ascend/ops/layernorm.py"
    calls = [
        _call("e1", "remote_edit", path=target),
        _call("e2", "remote_write", path=target),
        _call("e3", "remote_write_file", Path=target),
        _call("e4", "remote_edit_file", Path=target),
        _call("r1", "remote_read", path=target),
    ]
    observations, _ = target_access_observations(Trajectory(calls=calls), [target])
    assert {row["call_id"]: row["kind"] for row in observations} == {
        "e1": "edit",
        "e2": "edit",
        "e3": "edit",
        "e4": "edit",
        "r1": "read",
    }
    assert all(operation_kind(call) == "file" for call in calls)


@pytest.mark.tier0
def test_native_command_aliases_are_execution():
    run = _call("run", "remote_run_command", CommandLine="python -m pytest tests/test_npu.py")
    execute = _call("exec", "remote_exec_command", cmd="python -m pytest tests/test_npu.py")
    assert remote_execution(run) and remote_execution(execute) and _npu_test_call(run)
    assert operation_kind(run) == operation_kind(execute) == "execution"


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("remote_job", {"job_id": "job", "action": "status"}, "observation"),
        ("remote_write_stdin", {"session_id": "job", "chars": ""}, "observation"),
        ("remote_write_stdin", {"session_id": "job", "chars": "x"}, "control"),
        ("remote_manage_task", {"TaskId": "job", "Action": "status"}, "observation"),
        ("remote_manage_task", {"TaskId": "job", "Action": "list"}, "observation"),
        ("remote_manage_task", {"TaskId": "job", "Action": "kill"}, "control"),
        ("remote_manage_task", {"TaskId": "job", "Action": "send_input"}, "control"),
    ],
)
def test_native_job_operation_kinds(name, arguments, expected):
    assert operation_kind(_call("job", name, **arguments)) == expected


@pytest.mark.tier0
def test_empty_remote_write_stdin_poll_counts_as_empty_job_poll():
    empty = _call("empty", "remote_write_stdin", session_id="job", chars="")
    nonempty = _call("nonempty", "remote_write_stdin", session_id="job", chars="x")
    assert _validation_tail(Trajectory(calls=[empty]))["total_empty_job_polls"] == 1
    assert _validation_tail(Trajectory(calls=[nonempty]))["total_empty_job_polls"] == 0


def _pending_edit(name):
    command = "sed -i 's/a/b/' vllm_ascend/ops/layernorm.py"
    call = (
        _call("submitted", "remote_bash", command=command)
        if name == "remote_job"
        else _call("submitted", "remote_run_command", CommandLine=command)
    )
    call.result_observation = ToolResultObservation(
        source="dsh_tool_result" if name == "remote_job" else "claude_tool_result",
        result_schema=REMOTE_SCHEMA,
        classification="pending",
        operation_kind="execution",
        job_id="job-1",
        target_id="host-1",
        remote_status="running",
        classification_reason="explicit_remote_job_pending",
    )
    return call


def _terminal(name, arguments, operation):
    call = _call("confirmed", name, turn=2, **arguments)
    call.result_observation = ToolResultObservation(
        source="dsh_tool_result" if name == "remote_job" else "claude_tool_result",
        result_schema=REMOTE_SCHEMA,
        classification="business_success",
        operation_kind=operation,
        job_id="job-1",
        target_id=None if arguments.get("action") == "output" else "host-1",
        remote_status="completed",
        exit_code=0,
        classification_reason="explicit_remote_command_exit",
    )
    return call


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("name", "arguments", "operation", "confirms"),
    [
        ("remote_job", {"job_id": "job-1", "action": "status"}, "observation", True),
        ("remote_job", {"job_id": "job-1", "action": "output"}, "observation", False),
        ("remote_job", {"job_id": "job-1", "action": "list"}, "observation", False),
        ("remote_job", {"job_id": "other", "action": "status"}, "observation", False),
        ("remote_manage_task", {"TaskId": "job-1", "Action": "status"}, "observation", True),
        ("remote_manage_task", {"TaskId": "job-1", "Action": "list"}, "observation", False),
        ("remote_manage_task", {"TaskId": "job-1", "Action": "kill"}, "control", False),
        ("remote_manage_task", {"TaskId": "job-1", "Action": "send_input"}, "control", False),
        ("remote_manage_task", {"TaskId": "other", "Action": "status"}, "observation", False),
    ],
)
def test_manage_task_only_matching_status_confirms_command(name, arguments, operation, confirms):
    observations, _ = target_access_observations(
        Trajectory(calls=[_pending_edit(name), _terminal(name, arguments, operation)]),
        ["vllm_ascend/ops/layernorm.py"],
    )
    row = observations[0]
    assert (row["call_outcome"] == "success") is confirms
    if confirms:
        assert row["outcome_evidence"]["confirmed_exit_code"] == 0


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("host", "tools", "expected"),
    [
        ("codex", {"remote_exec_command"}, True),
        ("dsh", {"remote_bash"}, True),
        ("agy", {"remote_run_command"}, True),
        ("remote_probe", {"remote_probe"}, False),
        ("retired", {"remote_BashOutput"}, False),
    ],
)
def test_default_remote_dev_capability_is_one_to_one(host, tools, expected):
    assert supports_default_capability("remote-dev", tools) is expected


@pytest.mark.tier0
def test_numeric_codex_poll_kill_exclusion_empty_mcp_and_file_read():
    # 1. Empty MCP server catalog fails supports_default_capability for every component
    for comp in ("remote-dev", "knowledge"):
        assert supports_default_capability(comp, set()) is False

    # 2. Numeric session_id=42 on Codex remote_write_stdin confirms pending job "42"
    edit = ToolCall(
        id="c1",
        name="remote_exec_command",
        component="remote-dev",
        arguments={"cmd": "sed -i 's/x/y/' mod.py"},
        turn=1,
        started_sec=0.0,
        ended_sec=1.0,
        result_observation=ToolResultObservation(
            source="codex_mcp",
            result_schema=REMOTE_SCHEMA,
            classification="pending",
            operation_kind="execution",
            job_id="42",
            target_id="h1",
            remote_status="running",
            classification_reason="explicit_remote_job_pending",
        ),
    )
    poll = ToolCall(
        id="c2",
        name="remote_write_stdin",
        component="remote-dev",
        arguments={"session_id": 42, "action": "status"},
        turn=2,
        started_sec=1.0,
        ended_sec=2.0,
        result_observation=ToolResultObservation(
            source="codex_mcp",
            result_schema=REMOTE_SCHEMA,
            classification="business_success",
            operation_kind="observation",
            job_id="42",
            target_id="h1",
            remote_status="completed",
            exit_code=0,
            classification_reason="explicit_remote_command_exit",
        ),
    )
    obs, _ = target_access_observations(Trajectory(calls=[edit, poll]), ["mod.py"])
    assert obs[0]["call_outcome"] == "success"
    poll.arguments["session_id"] = 42.0
    unbound, _ = target_access_observations(Trajectory(calls=[edit, poll]), ["mod.py"])
    assert unbound[0]["call_outcome"] == "unknown"

    # 3. Control call (Action="kill") or different target_id cannot establish first_recorded_success_call_index
    test_cmd = ToolCall(
        id="t1",
        name="remote_run_command",
        component="remote-dev",
        arguments={"CommandLine": "pytest tests/test_npu.py"},
        turn=1,
        started_sec=0.0,
        ended_sec=1.0,
        result_observation=ToolResultObservation(
            source="codex_mcp",
            result_schema=REMOTE_SCHEMA,
            classification="pending",
            operation_kind="execution",
            job_id="j9",
            target_id="h1",
            remote_status="running",
            classification_reason="explicit_remote_job_pending",
        ),
    )
    kill_cmd = ToolCall(
        id="t2",
        name="remote_manage_task",
        component="remote-dev",
        arguments={"TaskId": "j9", "Action": "kill"},
        turn=2,
        started_sec=1.0,
        ended_sec=2.0,
        result_observation=ToolResultObservation(
            source="codex_mcp",
            result_schema=REMOTE_SCHEMA,
            classification="business_success",
            operation_kind="control",
            job_id="j9",
            target_id="h1",
            remote_status="killed",
            exit_code=0,
            classification_reason="explicit_remote_command_exit",
        ),
    )
    other_host_poll = ToolCall(
        id="t3",
        name="remote_manage_task",
        component="remote-dev",
        arguments={"TaskId": "j9", "Action": "status"},
        turn=3,
        started_sec=2.0,
        ended_sec=3.0,
        result_observation=ToolResultObservation(
            source="codex_mcp",
            result_schema=REMOTE_SCHEMA,
            classification="business_success",
            operation_kind="observation",
            job_id="j9",
            target_id="h2",
            remote_status="completed",
            exit_code=0,
            classification_reason="explicit_remote_command_exit",
        ),
    )
    assert (
        _validation_tail(Trajectory(calls=[test_cmd, kill_cmd, other_host_poll]))[
            "first_recorded_success_call_index"
        ]
        is None
    )

    # 4. Generated remote_read_file Path is extracted as read observation
    img = ToolCall(
        id="v1",
        name="remote_read_file",
        component="remote-dev",
        arguments={"Path": "plots/roofline.png"},
        turn=1,
        started_sec=0.0,
        ended_sec=0.5,
    )
    img_obs, _ = target_access_observations(Trajectory(calls=[img]), ["plots/roofline.png"])
    assert len(img_obs) == 1 and img_obs[0]["kind"] == "read"
