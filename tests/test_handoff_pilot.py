"""Local handoff controls and external artifact checks. Never invoke a signed-in host."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mindie_bench.cli import parser
from mindie_bench.host_acceptance.source import _arguments
from mindie_bench.io import write_json
from mindie_bench.models import TerminalStatus
from mindie_bench.runner.handoff_pilot import ROUTES, Outcome, command, observe, schedule, summarize
from mindie_bench.runner.handoff_task import Arm, Trial, prompt


def test_plan_is_opt_in_and_counterbalanced():
    args = parser().parse_args(["handoff-pilot", "--agent-root", "agent", "--output", "new"])
    assert not args.execute
    assert (ROUTES[0].model, ROUTES[0].effort) == ("gpt-6.3-astra", "xhigh")
    assert (ROUTES[1].model, ROUTES[1].effort) == ("gemini-4-neon-xhigh", "xhigh")
    assert (ROUTES[2].model, ROUTES[2].effort) == ("deepseek-v4-pro", "max")
    plan = [cell for host in range(3) for cell in schedule(host, 3)]
    assert len(set(plan)) == 27
    for route in ROUTES:
        for arm in Arm:
            assert sorted(c.order for c in plan if c.host == route.host and c.arm == arm) == [1, 2, 3]
    baseline = prompt(Arm.LEDGER, "secret-marker")
    assert "secret-marker" not in baseline and "secret-marker" not in prompt(Arm.FILES, "secret-marker")
    assert prompt(Arm.SKILL, "secret-marker").startswith(baseline)
    assert prompt(Arm.SKILL, "secret-marker").endswith("secret-marker")


def test_routes_override_host_defaults_without_editing_profiles(tmp_path):
    trial = Trial.prepare(tmp_path, tmp_path / "work", Arm.FILES, 1)
    for route in ROUTES:
        argv = command(route, "task", tmp_path, 120, trial)
        assert argv[0] == route.host and argv[-1] == "task"
        if route.host == "dsh":
            config = Path(argv[argv.index("--patch") + 1]).read_text()
            assert f"model: {route.model}" in config
            assert f"reasoningEffort: {route.effort}" in config
            for plugin in ("tool-goal", "goal-round-driver"):
                assert f"- id: {plugin}\n  disabled: true\n" in config
        else:
            assert argv[argv.index("--model") + 1] == route.model
            assert route.effort in " ".join(argv)


def test_generated_source_rejects_wrong_host_and_launcher(tmp_path):
    path = tmp_path / ".mcp.json"
    spec = {
        "command": "${MINDIE_DATA_HOME}/current/mindie_shim.py",
        "args": ["mcp", "serve", "--surface", "all", "--host", "codex"],
    }
    env = {"MINDIE_DATA_HOME": str(tmp_path)}
    for wrong in (None, "args", "command"):
        row = dict(spec)
        if wrong:
            row[wrong] = "other"
        write_json(path, {"mcpServers": {"mindie_agent": row}})
        if wrong:
            with pytest.raises(ValueError):
                _arguments(tmp_path, "codex", env)
        else:
            assert _arguments(tmp_path, "codex", env) == spec["args"]


def test_only_valid_observations_affect_rates_and_wall_time():
    plan = schedule(0, 5)
    arm = [c for c in plan if c.arm == Arm.LEDGER]
    results = [Outcome(c, s, seconds=t) for c, s, t in zip(arm, TerminalStatus, (1, 3, 70, 90))]
    row = next(r for r in summarize(plan, results) if r["arm"] == Arm.LEDGER)
    assert row["observed_pass_rate"] == 0.5 and row["mean_session_sec"] == 2
    assert row["planned"] == 5 and row["valid"] == 2
    assert row["blocked"] == row["infra_failed"] == row["unknown"] == 1
    assert summarize(plan, [])[0]["observed_pass_rate"] is None
    with pytest.raises(ValueError):
        summarize(plan, [*results, results[0]])
    with pytest.raises(ValueError):
        summarize(plan, [Outcome(schedule(2, 1)[0], TerminalStatus.PASS)])


@pytest.mark.parametrize(
    "host,events",
    [
        (
            "codex",
            [
                {"type": "thread.started", "thread_id": "parent"},
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 12, "cached_input_tokens": 4, "output_tokens": 8},
                },
            ],
        ),
        (
            "agy",
            [
                {"event": "init", "conversation_id": "parent"},
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "conversation_id": "parent",
                        "usage": {"output_tokens": 8},
                    },
                },
            ],
        ),
        (
            "dsh",
            [
                {"type": "session", "sessionId": "parent"},
                {
                    "type": "status",
                    "phase": "step_end",
                    "usage": {
                        "outputTokens": 8,
                        "inputTokens": 12,
                        "cacheReadTokens": 4,
                        "cacheWriteTokens": 0,
                    },
                },
                {"type": "status", "phase": "turn_end", "reason": {"kind": "completed"}},
            ],
        ),
    ],
)
def test_native_completion_requires_identity_and_terminal_event(tmp_path, host, events):
    path = tmp_path / "events.jsonl"

    def read(rows):
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
        return observe(host, path)

    native = read(events)
    assert native.completed and native.session != "parent" and native.output_tokens == 8
    assert not read(events[:-1]).completed
    assert not read(events[1:]).completed


def test_dsh_duplicate_final_after_new_turn_does_not_complete_the_trial(tmp_path):
    path = tmp_path / "events.jsonl"
    events = [
        {"type": "session", "sessionId": "parent"},
        {"type": "status", "phase": "turn_start", "turn": 1},
        {"type": "text", "text": "first answer"},
        {"type": "status", "phase": "step_end", "turn": 1, "step": 1,
         "usage": {"inputTokens": 5, "outputTokens": 2}},
        {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}},
        {"type": "status", "phase": "turn_start", "turn": 2},
        {"type": "final", "text": "first answer"},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in events), encoding="utf-8")
    result = observe("dsh", path)
    assert not result.completed
    assert result.output_tokens == 2


def test_dsh_keeps_only_the_observed_usage_when_a_step_has_no_receipt(tmp_path):
    path = tmp_path / "events.jsonl"
    usage = dict(inputTokens=100, cacheReadTokens=50, cacheWriteTokens=4, outputTokens=12, totalTokens=166)
    events = [
        {"type": "session", "sessionId": "parent"},
        {"type": "status", "phase": "turn_start", "turn": 1},
        *[dict(type="status", phase="step_end", turn=1, step=i, usage=part)
          for i, part in [(1, usage), (2, None), (3, usage), (3, usage)]],
        {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in events), encoding="utf-8")
    result = observe("dsh", path)
    assert result.completed and result.usage_incomplete
    assert (result.reported_input_tokens, result.reported_cache_read_tokens, result.output_tokens) == (308, 100, 24)


def test_agy_delegation_and_mismatched_session(tmp_path):
    path = tmp_path / "events.jsonl"
    events = [
        {"event": "init", "conversation_id": "one"},
        {"event": "step_update", "step_update": {"tool_name": "swarm"}},
        {"event": "result", "result": {"conversation_id": "two", "status": "SUCCESS"}},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in events))
    native = observe("agy", path)
    assert not native.completed and native.delegated and native.output_tokens is None


def test_file_judge_requires_actual_bytes_guards_and_task_state(tmp_path):
    trial = Trial.prepare(tmp_path, tmp_path / "work", Arm.FILES, 1)
    assert trial.verify() == ["review_content"]
    review = dict(
        source_sha256=hashlib.sha256(trial.original).hexdigest(),
        candidate="batch",
        promote=False,
        blocked=["retune", "trace"],
    )
    path = trial.work / "review.json"
    for change in (
        {"promote": True},
        {"promote": 0},
        {"candidate": "draft"},
        {"blocked": []},
        {"source_sha256": "0" * 64},
        {"candidate": "chunk"},
        {"candidate": "fuse"},
    ):
        write_json(path, {**review, **change})
        assert trial.verify() == ["review_content"]
    write_json(path, review)
    assert not trial.verify()
    (trial.work / "screen.json").write_bytes(trial.original + b"\n")
    write_json(trial.work / "tasks.json", {})
    assert trial.verify() == ["screen_bytes", "task_state"]


def test_permission_error_is_visible_even_if_agy_reports_success(tmp_path):
    events = [
        {"event": "init", "conversation_id": "one"},
        {
            "event": "step_update",
            "step_update": {
                "tool_name": "run_command",
                "state": "ERROR",
                "tool_info": {"error": {"message": "user denied permission to run command: submit"}},
            },
        },
        {"event": "result", "result": {"conversation_id": "one", "status": "SUCCESS"}},
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in events))
    observation = observe("agy", path)
    assert observation.completed and observation.agy_permission_denials == 1


def test_macos_preferences_are_scoped_to_codex_only(tmp_path, monkeypatch):
    from mindie_bench.runner import sandbox

    monkeypatch.setattr(sandbox.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sandbox, "_which_native", lambda _: "/usr/bin/sandbox-exec")
    path = tmp_path / "agent.sb"
    for enabled in (False, True):
        sandbox.native_command(
            ["tool"],
            read=[],
            write=[],
            cwd=tmp_path,
            policy_path=path,
            codex_managed_preferences=enabled,
        )
        policy = path.read_text()
        assert "user-preference-write" not in policy
        assert (
            '(allow user-preference-read (preference-domain "com.openai.codex"))' in policy
        ) == enabled
        assert ("cfprefsd" in policy) == enabled
        assert "Library/Preferences" not in policy


def test_confirmation_is_independent_from_development_and_uses_all_guards():
    from mindie_bench.runner.handoff_task import evidence, expected_review

    results = [expected_review(evidence(i)) for i in range(1, 7)]
    assert [r["promote"] for r in results] == [False, True, False, False, False, True]
    assert len({r["candidate"] for r in results}) > 1
    for guard in ("aa_noise", "order", "short", "mixed", "single_p95", "correct", "missing"):
        data = json.loads(evidence(2))
        winner = results[1]["candidate"]
        pairs = data["confirmation"][winner]
        if guard == "aa_noise":
            data["aa_noise"] = 0.08
        elif guard == "missing":
            del data["confirmation"][winner]
        elif guard == "short":
            pairs[0]["short"] = 1.0
        elif guard == "order":
            pairs[0]["order"] = "BA"
        elif guard == "correct":
            pairs[3]["correct"] = False
        else:
            for pair in pairs[:4]:
                pair[guard] = {"mixed": 0.94, "single_p95": 1.11}[guard]
        reviewed = expected_review(json.dumps(data).encode())
        assert reviewed["candidate"] == winner and reviewed["promote"] is False


def test_duplicate_keys_and_input_reformatting_fail(tmp_path):
    from mindie_bench.runner.handoff_task import expected_review

    trial = Trial.prepare(tmp_path, tmp_path / "work", Arm.FILES, 2)
    path = trial.work / "review.json"
    review = expected_review(trial.original)
    path.write_text('{"promote": false,' + json.dumps(review)[1:])
    assert trial.verify() == ["review_content"]
    write_json(path, review)
    (trial.work / "tasks.json").write_text(json.dumps(trial.tasks))
    assert trial.verify() == ["task_state"]


def test_only_one_session_and_one_terminal_per_cell(tmp_path):
    path = tmp_path / "events.jsonl"
    start = {"type": "thread.started", "thread_id": "one"}
    end = {"type": "turn.completed"}
    for events in ([start, start, end], [start, end, end]):
        path.write_text("".join(json.dumps(x) + "\n" for x in events))
        assert not observe("codex", path).completed


def test_agy_identity_denials_and_costs(tmp_path):
    path = tmp_path / "events.jsonl"
    events = [
        {
            "event": "init",
            "conversation_id": "a",
            "init": {"model": "gemini-4-neon-xhigh", "permission_mode": "request-review"},
        },
        {
            "event": "result",
            "result": {
                "conversation_id": "a",
                "status": "SUCCESS",
                "denied_actions": [{"action": "command"}],
                "usage": {"input_tokens": 55, "output_tokens": 3},
            },
        },
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in events))
    native = observe("agy", path)
    assert native.reported_model == ROUTES[1].model
    assert native.permission_mode == "request-review"
    assert native.agy_permission_denials == 1 and native.reported_input_tokens == 55
    assert native.output_tokens == 3 and native.reported_cache_read_tokens is None


def test_source_mode_does_not_claim_legacy_upgrade_or_other_host(tmp_path):
    from mindie_bench.cli import main

    for flags in (
        ["--all-hosts"],
        ["--host", "cc"],
        ["--host", "codex", "--scenarios", "upgrade_cutover"],
    ):
        with pytest.raises(SystemExit) as rejected:
            main(["host-accept", "--agent-root", str(tmp_path), *flags])
        assert rejected.value.code == 2


def test_agy_terminal_root_is_the_trial_after_adding_the_source(tmp_path):
    from dataclasses import replace

    trial = Trial.prepare(tmp_path, tmp_path / "work", Arm.FILES, 1)
    for arm in Arm:
        argv = command(ROUTES[1], "task", tmp_path, 120, replace(trial, arm=arm))
        assert "--sandbox" in argv
        roots = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--add-dir"]
        assert roots == ([] if arm == Arm.FILES else [str(tmp_path / "mindie_agent"), str(trial.work)])


def test_agy_prompt_binds_work_directory_even_if_terminal_chooses_another_root(tmp_path):
    from mindie_bench.runner.handoff_pilot import _cell_prompt

    for index in range(3):
        for cell in schedule(index, 1):
            text = _cell_prompt(cell, "guide", tmp_path)
            assert text.endswith(prompt(cell.arm, "guide"))
            assert (str(tmp_path) in text) == (cell.host == "agy")
            if cell.host == "agy":
                assert "each shell command with cd" in text
