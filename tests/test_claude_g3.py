"""Claude G3 identity and adapter contracts; fixture events are not native acceptance."""

import json
import os
import shlex
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from mindie_bench.integrations import claude_stop
from mindie_bench.models import HarnessConfig
from mindie_bench.runner.drivers.claude_code import ClaudeCodeDriver
from mindie_bench.runner.sandbox import native_command


def stop_event(tmp_path):
    return dict(
        hook_event_name="Stop",
        stop_hook_active=False,
        session_id="151d974a-c35e-42b1-8afe-396aa5e28685",
        prompt_id="native-prompt-id",
        transcript_path=str(tmp_path / "native.jsonl"),
        cwd=str(tmp_path / "workspace"),
    )


def test_claude_stop_preserves_native_prompt_identity_and_refuses_overwrite(tmp_path):
    event = stop_event(tmp_path)
    destination = tmp_path / "native-stop.json"
    command = [sys.executable, "-I", str(Path(claude_stop.__file__)), str(destination)]
    first = subprocess.run(command, input=json.dumps(event), text=True, capture_output=True)
    assert first.returncode == 0 and json.loads(first.stdout) == {}
    assert claude_stop.read_stop(destination) == event
    assert "turn_id" not in json.loads(destination.read_text())
    before = destination.read_bytes()
    repeated = subprocess.run(command, input=json.dumps(event), text=True, capture_output=True)
    assert repeated.returncode != 0
    assert "FileExistsError" in repeated.stderr
    assert destination.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"hook_event_name": "SessionEnd"},
        {"stop_hook_active": True},
        {"agent_id": "child"},
        {"prompt_id": ""},
        {"session_id": ""},
        {"cwd": "relative"},
        {"transcript_path": "relative.jsonl"},
    ],
)
def test_claude_stop_cannot_invent_foreground_identity_or_accept_another_hook(tmp_path, change):
    with pytest.raises(ValueError):
        claude_stop.validate_stop({**stop_event(tmp_path), **change})


def test_claude_stop_read_is_bounded(tmp_path):
    path = tmp_path / "oversized.json"
    path.write_bytes(b" " * (claude_stop.MAX_EVENT_BYTES + 1))
    with pytest.raises(ValueError, match="evidence bound"):
        claude_stop.read_stop(path)


@pytest.mark.parametrize("group", ["G0", "G1", "G2", "G3"])
def test_only_g3_enables_the_owned_native_stop_and_session_artifact(tmp_path, group):
    root = tmp_path / "profile"
    root.mkdir()
    claude = root / "claude"
    claude.mkdir()
    (root / "settings.json").write_text(json.dumps({"disableAllHooks": True}))
    (root / "mcp.json").write_text('{"mcpServers": {}}')
    profile = SimpleNamespace(
        root=root,
        env={"CLAUDE_CONFIG_DIR": str(claude)},
        fingerprint=dict(group=group, server_components={}),
    )
    config = HarnessConfig(
        name="claude-code",
        executable="/explicit/native/claude",
        model="explicit-model",
        expected_version="native-version",
        provider_url="http://127.0.0.1:1234",
        api_key_env="OWNED_FIXTURE_KEY",
    )
    command = ClaudeCodeDriver().command(profile, config)
    assert profile.env["CLAUDE_CODE_TMPDIR"] == str(root / "tmp")
    settings = json.loads((root / "settings.json").read_text())
    if group == "G3":
        assert "--no-session-persistence" not in command
        assert settings["disableAllHooks"] is False
        assert list(settings["hooks"]) == ["Stop"]
        hook = settings["hooks"]["Stop"][0]["hooks"][0]
        tokens = shlex.split(hook["command"], posix=True)
        assert tokens[0] == sys.executable.replace("\\", "/")
        assert "mindie_bench.integrations.claude_stop" in tokens
        assert tokens[-1] == (root / "native-stop.json").as_posix()
    else:
        assert "--no-session-persistence" in command
        assert settings["disableAllHooks"] is True and "hooks" not in settings
    assert json.loads((claude / "settings.json").read_text()) == {"model": "explicit-model"}


def test_claude_native_stream_session_is_exact_and_cannot_change():
    driver = ClaudeCodeDriver()
    driver.consume({"type": "system", "subtype": "init", "session_id": "native-session"}, 0, 0)
    assert driver.trajectory().native_session_id == "native-session"
    with pytest.raises(ValueError, match="changed"):
        driver.consume({"type": "result", "session_id": "another-session"}, 1, 1)
    with pytest.raises(ValueError, match="no native session"):
        ClaudeCodeDriver().consume({"type": "system", "subtype": "init"}, 0, 0)


@pytest.fixture
def actual_claude_session(tmp_path, monkeypatch, request):
    """Real native hooks/transcript; local protocol fixture makes no paid model call."""
    executable = os.environ.get("MINDIE_BENCH_TEST_CLAUDE_BIN")
    if not executable:
        pytest.skip("requires an explicit native Claude binary")
    requests = []
    reject_advice = getattr(request, "param", None) == "rejected"
    native_tool = getattr(request, "param", None) == "native_tool"

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, request))
            if self.path.endswith("/count_tokens"):
                body = json.dumps({"input_tokens": 1}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            text = """## Root cause hypothesis
On this isolated CPU workspace, the repro path appears to resolve outside its workspace.
## Verification evidence
This protocol fixture has no actual business test; rerun the repro to verify any repair.
## Applicability
This example applies only to this isolated CPU repro and proves no NPU behavior.
"""
            if reject_advice:
                text += "\nNever use ACLGraph on Ascend.\n"
            message = dict(
                id="msg_protocol_fixture",
                type="message",
                role="assistant",
                model=request["model"],
                content=[],
                stop_reason=None,
                stop_sequence=None,
                usage=dict(
                    input_tokens=10,
                    output_tokens=0,
                    cache_creation_input_tokens=2,
                    cache_read_input_tokens=3,
                ),
            )
            structured = next(
                (tool for tool in request.get("tools", []) if tool["name"] == "StructuredOutput"),
                None,
            )
            has_tool_result = any(
                block.get("type") == "tool_result"
                for message in request.get("messages", [])
                if isinstance(message.get("content"), list)
                for block in message["content"]
                if isinstance(block, dict)
            )
            submit_tool = structured or native_tool and not has_tool_result
            if structured:
                identifiers = structured["input_schema"]["properties"]["blocks"]["items"]["properties"][
                    "block_id"
                ]["enum"]
                metadata = dict(
                    blocks=[
                        dict(
                            block_id=identity,
                            title="Isolated CPU repro observation",
                            summary="Protocol fixture only. The repro needs independent validation.",
                        )
                        for identity in identifiers
                    ],
                    navigation=dict(
                        title="Isolated CPU repro",
                        summary="Protocol fixture with unverified repro path hypothesis.",
                    ),
                )
                start = dict(
                    type="tool_use", id="tool_summary_fixture", name="StructuredOutput", input={}
                )
                delta = dict(type="input_json_delta", partial_json=json.dumps(metadata))
            elif submit_tool:
                start = dict(type="tool_use", id="tool_native_fixture", name="Bash", input={})
                delta = dict(
                    type="input_json_delta",
                    partial_json=json.dumps(
                        dict(
                            command="printf 'native-tool-canary\\n'",
                            description="Run the owned local protocol canary",
                        )
                    ),
                )
            else:
                start = dict(type="text", text="")
                delta = dict(type="text_delta", text=text)
            events = [
                ("message_start", dict(type="message_start", message=message)),
                (
                    "content_block_start",
                    dict(type="content_block_start", index=0, content_block=start),
                ),
                (
                    "content_block_delta",
                    dict(type="content_block_delta", index=0, delta=delta),
                ),
                ("content_block_stop", dict(type="content_block_stop", index=0)),
                (
                    "message_delta",
                    dict(
                        type="message_delta",
                        delta=dict(
                            stop_reason="tool_use" if submit_tool else "end_turn", stop_sequence=None
                        ),
                        usage=dict(output_tokens=20),
                    ),
                ),
                ("message_stop", dict(type="message_stop")),
            ]
            body = "".join(f"event: {kind}\ndata: {json.dumps(value)}\n\n" for kind, value in events)
            encoded = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def close():
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    request.addfinalizer(close)
    root, workspace = tmp_path / "profile", tmp_path / "workspace"
    root.mkdir()
    workspace.mkdir()
    home, claude = root / "home", root / "claude"
    home.mkdir()
    claude.mkdir()
    env = {
        "HOME": str(home),
        "CLAUDE_CONFIG_DIR": str(claude),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
        "TMPDIR": str(tmp_path),
        "ANTHROPIC_API_KEY": "loopback-protocol-fixture",
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "MAX_THINKING_TOKENS": "0",
    }
    (root / "settings.json").write_text('{"disableAllHooks":true}')
    (root / "mcp.json").write_text('{"mcpServers":{}}')
    profile = SimpleNamespace(root=root, env=env, fingerprint=dict(group="G3", server_components={}))
    config = SimpleNamespace(executable=executable, model="claude-sonnet-4-6", reasoning_effort=None)
    driver = ClaudeCodeDriver()
    command = native_command(
        [
            *driver.command(profile, config),
            "--tools",
            "Bash" if native_tool else "",
            "--include-hook-events",
        ],
        read=[
            Path(executable).resolve(),
            Path(sys.prefix).resolve(),
            Path(sys.base_prefix).resolve(),
            Path(claude_stop.__file__).resolve().parents[2],
            # Native Bun/ICU maps the macOS system timezone data at startup.
            *([Path("/private/var/db/timezone")] if sys.platform == "darwin" else []),
        ],
        write=[root, workspace],
        cwd=workspace,
        policy_path=tmp_path / "native.sb",
        gateway_port=server.server_port,
    )
    result = subprocess.run(
        command,
        input="Describe this isolated repro observation briefly.",
        env=env,
        cwd=workspace,
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    for index, event in enumerate(events):
        driver.consume(event, index, 0)
    trajectory = driver.trajectory()
    assert trajectory.native_completed
    actual = claude_stop.read_stop(root / "native-stop.json")
    assert actual["session_id"] == trajectory.native_session_id
    assert actual["prompt_id"] and "turn_id" not in actual
    assert requests and all(path.startswith("/v1/messages") for path, _ in requests)
    native = dict(
        harness="claude-code",
        session_id=trajectory.native_session_id,
        cwd=str(workspace),
        transcript_path=actual["transcript_path"],
        stop_event_path=str(root / "native-stop.json"),
    )
    return dict(
        root=root,
        env=env,
        native=native,
        requests=requests,
        trajectory=trajectory,
    )


def test_actual_claude_stop_and_component_transcript_with_loopback_provider(actual_claude_session):
    assert actual_claude_session["native"]["harness"] == "claude-code"


@pytest.mark.parametrize("actual_claude_session", ["native_tool"], indirect=True)
def test_actual_claude_native_tool_result_reaches_its_next_provider_turn(actual_claude_session):
    case = actual_claude_session
    calls = case["trajectory"].calls
    assert len(calls) == 1 and calls[0].name == "Bash" and calls[0].is_error is False
    results = [
        block
        for _, value in case["requests"]
        for message in value.get("messages", [])
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert len(results) == 1
    assert "native-tool-canary" in json.dumps(results[0]["content"])
