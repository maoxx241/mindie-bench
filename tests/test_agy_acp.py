"""ACP contract tests. All subprocesses are disposable local fixtures with no login or network."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from mindie_bench.runner.drivers.agy_acp import (
    AcpProtocolError,
    AcpResult,
    _allowed,
    _Client,
    quota_reset_seconds,
    run_agy,
)
from mindie_bench.runner.native_mount import NativeMount

MODEL = "gemini-4-neon-xhigh"
QUOTA = "⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in "
USAGE = {
    "inputTokens": 7,
    "cachedReadTokens": 6,
    "cachedWriteTokens": 1,
    "outputTokens": 4,
    "thoughtTokens": 2,
    "totalTokens": 18,
}
SELECTED = {
    "configOptions": [
        {"category": "model", "currentValue": "gemini-4-neon"},
        {"category": "thought_level", "currentValue": "xhigh"},
    ]
}
SESSION = {
    "sessionId": "one",
    "models": {"availableModels": [{"modelId": MODEL}]},
    "configOptions": [
        {
            "category": "thought_level",
            "id": "level",
            "currentValue": "high",
            "options": [{"value": "high"}, {"value": "xhigh"}],
        }
    ],
}
IDENTITY = {"ServerName": "mindie", "ToolName": "kb_query"}
MCP_CALL = {"kind": "execute", "name": "call_mcp_tool", "args": IDENTITY, "rawInput": IDENTITY}


def reply(identity, value):
    return {"jsonrpc": "2.0", "id": identity, "result": value}


def update(kind, **kwargs):
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": "one", "update": {"sessionUpdate": kind, **kwargs}},
    }


def request_permission(tool, *kinds):
    return {
        "jsonrpc": "2.0",
        "method": "session/request_permission",
        "id": "permission",
        "params": {
            "sessionId": "one",
            "toolCall": tool,
            "options": [{"kind": kind, "optionId": "opt-" + kind} for kind in kinds],
        },
    }


def responses(*extra, usage=USAGE):
    return [
        reply(1, {"protocolVersion": 1}),
        reply(2, SESSION),
        reply(3, {}),
        reply(4, SELECTED),
        *extra,
        reply(5, {"stopReason": "end_turn", "usage": usage}),
    ]


def exercise(tmp_path, rows):
    sent = []
    result = _Client(sent.append, iter(rows).__next__, None).run("public task", tmp_path)
    return sent, result


def test_acp_single_session_explicit_xhigh_and_final_usage_only(tmp_path):
    sent, result = exercise(
        tmp_path,
        responses(
            update("usage_update", used=0, size=1048576),
            update("usage_update", _meta={"antigravity": {"turnUsage": USAGE}}),
            update("agent_thought_chunk", content={"type": "text", "text": "private"}),
            update("agent_message_chunk", content={"type": "text", "text": "answer"}),
            request_permission({"name": "edit_file", "kind": "edit"}, "allow_always", "allow_once"),
            request_permission(MCP_CALL, "allow_once"),
        ),
    )
    assert [item["method"] for item in sent[:5]] == [
        "initialize",
        "session/new",
        "session/set_model",
        "session/set_config_option",
        "session/prompt",
    ]
    assert sent[1]["params"] == {"cwd": str(tmp_path), "mcpServers": []}
    assert sent[2]["params"] == {"sessionId": "one", "modelId": MODEL}
    assert sent[3]["params"] == {"sessionId": "one", "configId": "level", "value": "xhigh"}
    assert sent[4]["params"]["prompt"] == [{"type": "text", "text": "public task"}]
    assert sent[5]["result"]["outcome"]["optionId"] == "opt-allow_once"
    assert sent[6]["result"]["outcome"] == {"outcome": "cancelled"}
    assert result.completed and result.denials == 1 and not result.delegated
    assert result.answer == "answer" and result.session_digest != "one"
    assert result.tokens.complete and result.tokens.output == 4
    assert result.tokens.input_uncached == 8 and result.tokens.input_cached == 6
    saved = result.model_dump_json()
    assert all(s not in saved for s in ['"answer"', "private", "public task"])
    assert json.loads(saved)["tokens"]["output"] == 4


def test_snapshot_is_not_a_final_usage_report(tmp_path):
    _, result = exercise(
        tmp_path,
        responses(update("usage_update", _meta={"antigravity": {"turnUsage": USAGE}}), usage=None),
    )
    assert result.completed and not result.tokens.complete


@pytest.mark.parametrize(
    ("notice", "seconds"),
    [
        ("\n" + QUOTA + "1h32m35s.\n", 5555),
        (QUOTA + "1h33m37s.", 5617),
        ("\r\n" + QUOTA + "8m4s.\r\n", 484),
        (QUOTA + "1s.", 1),
        (QUOTA + "24h0m0s.", 86400),
    ],
)
def test_quota_notice_has_a_bounded_countdown(notice, seconds):
    assert quota_reset_seconds(notice) == seconds


@pytest.mark.parametrize(
    "duration",
    [
        "0s", "24h0m1s", "60m1s", "1h60m0s", "1h0m60s", "-5s", "1h2s", "1.5s", "９s",
        pytest.param("9" * 5000 + "s", id="huge"),
    ],
)
def test_quota_notice_rejects_invalid_or_unbounded_durations(duration):
    assert quota_reset_seconds(QUOTA + duration + ".") is None


@pytest.mark.parametrize(
    "answer",
    [
        "Individual quota reached.",
        "示例\n" + QUOTA + "1h32m35s.",
        "> " + QUOTA + "1h32m35s.",
        "```\n" + QUOTA + "1h32m35s.\n```",
        QUOTA + "1h32m35s.\n已处理。",
        QUOTA + "1h32m35s",
        QUOTA.replace("Individual", "Team") + "1h32m35s.",
    ],
)
def test_quota_mentions_and_tool_titles_do_not_block_a_model_answer(tmp_path, answer):
    notice = QUOTA + "1h32m35s."
    _, result = exercise(
        tmp_path,
        responses(
            update("tool_call", name="run_command", title=notice),
            update("agent_thought_chunk", content={"type": "text", "text": notice}),
            update("agent_message_chunk", content={"type": "text", "text": answer}),
        ),
    )
    assert quota_reset_seconds(answer) is None
    assert result.completed and result.host_error is None and result.retry_after_seconds is None
    assert result.answer == answer


@pytest.mark.parametrize("usage", [None, {"outputTokens": 4}, USAGE])
def test_quota_end_turn_after_tool_use_preserves_final_usage_without_grading(tmp_path, usage):
    notice = "\n" + QUOTA + "1h32m35s.\n"
    _, result = exercise(
        tmp_path,
        responses(
            request_permission({"name": "run_command", "kind": "execute"}, "allow_once"),
            update("tool_call_update", name="run_command", status="completed"),
            update("usage_update", _meta={"antigravity": {"turnUsage": USAGE}}),
            update("agent_message_chunk", content={"type": "text", "text": notice[:13]}),
            update("agent_message_chunk", content={"type": "text", "text": notice[13:]}),
            usage=usage,
        ),
    )
    assert not result.completed and not result.delegated and not result.denials
    assert result.answer == notice and result.host_error == "quota_exhausted"
    assert result.retry_after_seconds == 5555
    assert result.tokens.complete == (usage == USAGE)
    assert result.tokens.output == (4 if usage else 0)
    assert result.tokens.input_uncached == (8 if usage == USAGE else 0)
    saved = json.loads(result.model_dump_json())
    assert "answer" not in saved and saved["retry_after_seconds"] == 5555
    assert saved["host_error"] == "quota_exhausted" and saved["tokens"]["output"] == result.tokens.output
    for invalid in ({"completed": True}, {"retry_after_seconds": None}, {"host_error": None}):
        with pytest.raises(ValueError):
            AcpResult.model_validate(saved | {"answer": notice} | invalid)


@pytest.mark.parametrize(
    "change",
    [
        {"name": "other", "title": "mindie kb_query"},
        {"name": "other", "kind": "read"},
        {"rawInput": IDENTITY | {"ServerName": "other"}},
        {"args": IDENTITY | {"ToolName": "remote_bash"}},
        {"args": {"ServerName": "mindie", "ToolName": "kb_explain"}},
        {"args": {}},
        {"rawInput": None},
        {"kind": "read"},
    ],
)
def test_permissions_require_both_identities_not_a_display_title(tmp_path, change):
    mount = NativeMount(Path(tmp_path.anchor) / "broker.sock", frozenset({"kb_query"}))
    assert _allowed(MCP_CALL, mount)
    assert not _allowed(MCP_CALL | change, mount)
    assert not _allowed(MCP_CALL, None)
    assert not _allowed(MCP_CALL, NativeMount(mount.socket_path, frozenset()))


def test_approval_is_never_permanent_or_granted_to_delegation(tmp_path):
    sent, result = exercise(
        tmp_path,
        responses(
            request_permission({"name": "run_command", "kind": "execute"}, "allow_always"),
            request_permission({"name": "invoke_subagent", "kind": "execute"}, "allow_once"),
        ),
    )
    assert all(r["result"]["outcome"] == {"outcome": "cancelled"} for r in sent[5:])
    assert result.delegated and not result.completed and result.denials == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"jsonrpc": "2.0", "id": True, "result": {}},
        {"jsonrpc": "2.0", "id": 5, "result": {}, "error": {"code": 1}},
        {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "other", "update": {}}},
        {
            "jsonrpc": "2.0",
            "method": "session/request_permission",
            "params": {"sessionId": "other"},
            "id": 19,
        },
        update("tool_call", name="invoke_subagent"),
        update("config_option_update", configOptions=[]),
    ],
)
def test_different_session_protocol_failure_or_delegation_blocks(tmp_path, bad):
    with pytest.raises(AcpProtocolError):
        exercise(tmp_path, responses(bad))


def test_does_not_prompt_if_effort_is_not_confirmed(tmp_path):
    sent = []
    bad = responses()
    bad[3] = reply(
        4,
        {
            "configOptions": [
                {"category": "model", "currentValue": "gemini-4-neon"},
                {"category": "thought_level", "currentValue": "high"},
            ]
        },
    )
    with pytest.raises(AcpProtocolError):
        _Client(sent.append, iter(bad).__next__, None).run("task", tmp_path)
    assert all(e["method"] != "session/prompt" for e in sent)


def test_outer_sandbox_is_required(tmp_path):
    with pytest.raises(ValueError):
        run_agy("task", tmp_path, {}, [], 2)


@pytest.mark.skipif(os.name != "posix", reason="Native process transport is POSIX-only")
@pytest.mark.parametrize("quota", [False, True])
def test_real_acp_pipe_closes_stdin_and_preserves_token_counts(tmp_path, quota):
    # This prefix is a local process fixture. It ignores trailing arguments and starts no model.
    events = []
    if quota:
        events.append(update("agent_message_chunk", content={"type": "text", "text": QUOTA + "1h33m37s."}))
    helper = tmp_path / "fake.py"
    helper.write_text(
        "import json,sys\n"
        "assert sys.argv[1:3]==['agy','acp'] and '--sandbox' in sys.argv\n"
        f"for message in {responses(usage=None if quota else USAGE)!r}:\n"
        "    request=json.loads(sys.stdin.readline())\n"
        "    assert request['id']==message['id']\n"
        "    if request['method']=='session/prompt':\n"
        f"        for event in {events!r}: print(json.dumps(event),flush=True)\n"
        "    print(json.dumps(message),flush=True)\n"
        "assert sys.stdin.readline()==''\n"
    )
    result = run_agy("task", tmp_path, {}, [sys.executable, "-I", str(helper)], 5)
    if quota:
        assert not result.completed and not result.tokens.complete
        assert result.host_error == "quota_exhausted" and result.retry_after_seconds == 5617
    else:
        assert result.completed and result.tokens.complete and result.tokens.output == 4
