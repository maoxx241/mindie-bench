import hashlib
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from conftest import noop_true

from mindie_bench.models import (
    Group,
    GroupConfig,
    HarnessConfig,
    TerminalStatus,
)
from mindie_bench.runner.drivers import driver_for
from mindie_bench.runner.gateway import Gateway
from mindie_bench.runner.trial_finalize import run_g3_capture


def test_budget_refusal_journals_zero_new_admission_with_settled_first_request(case, monkeypatch):
    accepted = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            accepted.append(self.rfile.read(int(self.headers["Content-Length"])))
            raw = b'data: {"type":"response.completed","response":{"usage":{"input_tokens":12,"output_tokens":3}}}\n\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_BROKER_KEY", "zero-paid-mock")
    harness = HarnessConfig(
        name="codex",
        executable=str(noop_true()),
        model="mock",
        expected_version="test",
        api_key_env="TEST_BROKER_KEY",
        provider_url=f"http://127.0.0.1:{server.server_port}/v1",
    )
    case["spec"].budget.max_turns = 1
    journal = case["root"] / "broker.jsonl"
    try:
        with Gateway(harness, case["spec"], case["task"], case["repo"], journal) as gateway:
            first = json.dumps({"model": "mock", "input": "first"}).encode()
            request = urllib.request.Request(
                gateway.url + "/v1/responses", data=first, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                assert response.status == 200
                response.read()
            # The final admitted request may still complete its native turn.
            assert gateway.stop_reason is None
            second = json.dumps({"model": "mock", "input": "a distinct second request"}).encode()
            request = urllib.request.Request(
                gateway.url + "/v1/responses", data=second, headers={"Content-Type": "application/json"}
            )
            with pytest.raises(urllib.error.HTTPError) as failure:
                urllib.request.urlopen(request, timeout=5)
            assert failure.value.code == 429
            gateway.finish_inference()
            assert gateway.model_calls == len(accepted) == 1
            assert gateway.stop_reason == "max_turns"
            assert gateway.metered_tokens().complete
            assert not gateway.unknown
        events = [json.loads(line) for line in journal.read_text().splitlines()]
        rejected = [event for event in events if event["kind"] == "model_admission_rejected"]
        assert len(rejected) == 1
        assert rejected[0]["reason"] == "max_turns"
        assert rejected[0]["http_status"] == 429
        assert rejected[0]["request_sha256"] == hashlib.sha256(second).hexdigest()
        assert rejected[0]["admitted_model_calls"] == rejected[0]["limit"] == 1
        assert "input" not in rejected[0]
        assert sum(event["kind"] == "model_start" for event in events) == 1
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


@pytest.mark.parametrize("harness", ["codex", "claude-code", "kimi", "dsh"])
def test_oracle_pass_without_native_completion_never_starts_distillation(tmp_path, monkeypatch, harness):
    from mindie_bench.runner import trial_finalize

    driver = driver_for(harness)
    openings = {
        "codex": {"type": "thread.started", "thread_id": "unfinished"},
        "claude-code": {"type": "system", "subtype": "init", "session_id": "unfinished"},
        "kimi": {"role": "meta", "type": "turn.step.retrying", "step": 1},
        "dsh": {"type": "session", "sessionId": "unfinished", "cwd": str(tmp_path)},
    }
    driver.consume(openings[harness], 0, 0)
    trajectory = driver.trajectory()
    (tmp_path / "instruction.md").write_text("Repair the parser.\n")
    profile = SimpleNamespace(
        corpus=tmp_path / "corpus",
        private_env={},
    )
    task = SimpleNamespace(task=SimpleNamespace(instance_id="repair", role="train", cluster="cpu"))
    config = SimpleNamespace(harness=SimpleNamespace(name=harness), groups={Group.G3: GroupConfig()})
    auxiliary = {"agent_budget_exhausted": True, "native_process": {"stop_reason": "max_turns"}}
    primary = {"resolved": True, "reward": 1.0, "performance_metrics": {"oracle_status": "intact"}}
    monkeypatch.setattr(trial_finalize, "capture_seed", lambda **k: pytest.fail("capture was started"))

    with pytest.raises(ValueError, match="completed native"):
        run_g3_capture(
            task_root=tmp_path, task=task, config=config, group=Group.G3,
            status=TerminalStatus.PASS, primary=primary, trajectory=trajectory,
            profile=profile, workspace=tmp_path, driver=driver, trial_dir=tmp_path,
            fingerprint={"benchmark_source_sha256": "source"}, knowledge_paths=[],
            auxiliary=auxiliary, errors=[],
        )

    assert primary["reward"] == 1.0
    assert auxiliary["business_terminal_status"] == "completed_pass"
    assert auxiliary["capture"]["stage"] == "native_admission"
    assert auxiliary["capture"]["native_completed"] is False
    assert auxiliary["capture_model_calls"] == 0
    assert not profile.corpus.exists()


def test_prompt_and_verified_seed_hash_include_only_public_edit_scope(case, monkeypatch):
    from mindie_bench.evaluation.edit_scope import instruction_sha256, public_instruction
    from mindie_bench.models import TaskSpec
    from mindie_bench.runner import trial_finalize
    from mindie_bench.runner.trial_preflight import build_agent_prompt

    root = case["task"]
    with (root / "task.toml").open("a") as spec:
        spec.write('\n[edit_scope]\nfiles = ["public.py"]\nprefixes = ["tests/"]\n')
    task = TaskSpec.load(root)
    profile = SimpleNamespace(fingerprint={}, corpus=case["root"] / "projected")
    text = public_instruction(root, task=task)
    assert "public.py" in text and "tests/" in text and "module.py" not in text
    for remote in (None, SimpleNamespace(path="/slot")):
        prompt = build_agent_prompt(profile, root, remote=remote, devices=[0])
        assert prompt.startswith(text) and "module.py" not in prompt

    def capture(**kwargs):
        assert kwargs["evidence"]["instruction_sha256"] == instruction_sha256(text)
        assert "public.py" in kwargs["title"] and "module.py" not in kwargs["title"]
        profile.corpus.mkdir()
        return {"corpus_lint": {"status": "passed"}}

    monkeypatch.setattr(trial_finalize, "capture_seed", capture)
    config = case["config"]
    config.groups[Group.G3] = GroupConfig()
    trajectory = SimpleNamespace(
        native_completed=True, native_error=None, public_messages=[{"role": "assistant", "text": "Done."}],
    )
    run_g3_capture(
        task_root=root, task=task, config=config, group=Group.G3, status=TerminalStatus.PASS,
        primary={"reward": 1, "resolved": True}, trajectory=trajectory, profile=profile,
        workspace=case["repo"], driver=None, trial_dir=case["root"],
        fingerprint={"benchmark_source_sha256": "source"}, knowledge_paths=[], auxiliary={}, errors=[],
    )
