"""Unified MindIE-Agent remote MCP tool names and host-specific job arguments."""

from collections.abc import Mapping

_COMMON = frozenset({
    "remote_read", "remote_write", "remote_edit", "remote_apply_patch",
    "remote_glob", "remote_grep", "remote_ls",
})
_TASK = frozenset({
    "remote_Read", "remote_Write", "remote_Edit", "remote_ApplyPatch",
    "remote_Glob", "remote_Grep", "remote_Ls", "remote_Bash", "remote_Task",
})
REMOTE_SURFACES = {
    "codex": _COMMON | {"remote_exec_command", "remote_write_stdin"},
    "dsh": _COMMON | {"remote_bash", "remote_job"},
    "agy": frozenset({
        "remote_read_file", "remote_write_file", "remote_edit_file", "remote_apply_patch",
        "remote_find_by_name", "remote_grep_search", "remote_list_dir",
        "remote_run_command", "remote_manage_task",
    }),
    "claude-code": _TASK,
    "kimi": _TASK,
}
EXECUTION = frozenset({"remote_bash", "remote_Bash", "remote_exec_command", "remote_run_command"})
JOB_FOR_EXECUTION = {
    "remote_bash": "remote_job",
    "remote_Bash": "remote_Task",
    "remote_exec_command": "remote_write_stdin",
    "remote_run_command": "remote_manage_task",
}
JOB_IDS = {
    "remote_job": "job_id",
    "remote_Task": "task_id",
    "remote_write_stdin": "session_id",
    "remote_manage_task": "TaskId",
}
REMOTE_FILES = frozenset().union(*REMOTE_SURFACES.values()) - EXECUTION - JOB_IDS.keys()


def job_action(name: str, args: Mapping[str, object]) -> str | None:
    """Match the SDK's four public spellings, including Codex's implicit output poll."""
    if name not in JOB_IDS:
        return None
    if name == "remote_manage_task":
        action = args.get("Action")
        if action == "send_input":
            return "stdin"
        if action == "kill":
            return "stop"
        return action if action in ("status", "output", "list") else None
    action = args.get("action")
    if action is None and name == "remote_write_stdin":
        return "stdin" if args.get("chars") or args.get("eof") else "output"
    return action if action in ("status", "output", "list", "stdin", "stop") else None


def job_argument_identity(name: str, args: Mapping[str, object]) -> str | None:
    """Require the one ID field that the selected SDK adapter consumes."""
    key = JOB_IDS.get(name)
    if not key or (set(JOB_IDS.values()) & args.keys()) != {key}:
        return None
    value = args[key]
    if key == "session_id" and type(value) is int and 0 <= value <= 2**53 - 1:
        return str(value)
    return value.strip() if isinstance(value, str) and value.strip() else None
