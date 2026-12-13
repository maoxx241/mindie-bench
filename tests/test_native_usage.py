"""Reported usage is independent of provider success and SDK calls."""

from __future__ import annotations

import pytest

from mindie_bench.runner.drivers.dsh import DshDriver
from mindie_bench.runner.drivers.native_usage import native_usage

DSH = {
    "inputTokens": 11,
    "cacheReadTokens": 15,
    "cacheWriteTokens": 2,
    "outputTokens": 7,
    "totalTokens": 35,
}
AGY = {
    "inputTokens": 11,
    "cachedReadTokens": 15,
    "cachedWriteTokens": 2,
    "outputTokens": 7,
    "thoughtTokens": 4,
    "totalTokens": 35,
}


@pytest.mark.parametrize(("host", "data"), [("dsh", DSH), ("agy", AGY)])
def test_separate_counters_and_no_reasoning_double_count(host, data):
    counts = native_usage(host, data)
    assert counts.complete
    assert (counts.input_uncached, counts.input_cached, counts.cache_creation, counts.output) == (
        13,
        15,
        2,
        7,
    )
    for edited in (
        {"totalTokens": 34},
        {"totalTokens": False},
        {"inputTokens": None},
        {"outputTokens": 0},
        {"inputTokens": -1},
    ):
        assert not native_usage(host, data | edited).complete
    assert not native_usage(host, {k: 0 for k in data}).complete
    assert not native_usage(host, None).complete


def test_distinct_contracts_and_context_updates_are_not_billed():
    assert not native_usage("agy", DSH).complete
    assert not native_usage("dsh", AGY).complete
    assert not native_usage("agy", {"used": 0, "size": 1048576}).complete
    assert not native_usage("agy", AGY | {"thoughtTokens": 8}).complete
    assert not native_usage("agy", {k: v for k, v in AGY.items() if k != "totalTokens"}).complete
    assert native_usage("dsh", {k: v for k, v in DSH.items() if k != "totalTokens"}).complete


@pytest.mark.parametrize(
    ("sequence", "charged", "complete"),
    [
        ([(1, DSH), (2, DSH)], 2, True),
        ([(1, DSH), (1, DSH)], 1, False),
        ([(1, DSH), (3, DSH)], 2, False),
        ([(1, None), (2, DSH)], 1, False),
        ([(1, DSH | {"totalTokens": 36})], 1, False),
        ([(1, DSH), (False, DSH)], 1, False),
    ],
)
def test_bad_metering_does_not_erase_native_completion(sequence, charged, complete):
    driver = DshDriver()
    driver.consume({"type": "session", "sessionId": "s"}, 0, 1)
    for step, usage in sequence:
        driver.consume(
            {"type": "status", "phase": "step_end", "turn": 1, "step": step, "usage": usage}, 0, 1
        )
    driver.consume(
        {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}}, 1, 1
    )
    trace = driver.trajectory()
    assert trace.native_completed
    assert trace.tokens.complete is complete
    assert trace.tokens.output == 7 * charged
    assert trace.tokens.input_uncached == 13 * charged


def test_second_turn_missing_a_report_is_not_free():
    driver = DshDriver()
    for turn in (1, 2):
        driver.consume({"type": "status", "phase": "turn_start", "turn": turn}, 0, 1)
        if turn == 1:
            driver.consume(
                {"type": "status", "phase": "step_end", "turn": turn, "step": 1, "usage": DSH}, 0, 1
            )
        driver.consume(
            {"type": "status", "phase": "turn_end", "turn": turn, "reason": {"kind": "completed"}}, 1, 1
        )
    assert not driver.trajectory().tokens.complete


WARNINGS = [
    "Client.listResources() called but server does not advertise resources capability - returning empty list",
    "Client.listResourceTemplates() called but server does not advertise resources capability - returning empty list",
]


def test_dsh_warnings_are_exact_and_do_not_change_completion_or_usage(tmp_path):
    import json

    from mindie_bench.runner.handoff_pilot import observe

    path = tmp_path / "live.jsonl"
    opening = json.dumps({"type": "session", "sessionId": "one"})
    usage = json.dumps({"type": "status", "phase": "step_end", "turn": 1, "step": 1, "usage": DSH})
    terminal = json.dumps(
        {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}}
    )
    path.write_bytes("\r\n".join([opening, *WARNINGS, usage, terminal]).encode())
    result = observe("dsh", path)
    assert result.resource_warnings == 2 and result.completed
    assert result.reported_input_tokens == 28 and result.output_tokens == 7
    assert result.reported_cache_read_tokens == 15
    with pytest.raises(json.JSONDecodeError):
        observe("codex", path)
    for bad_line in (
        WARNINGS[0] + " invalid",
        " " + WARNINGS[1],
        "null",
        "Client.listResources() called",
    ):
        path.write_text("\n".join([opening, bad_line, usage, terminal]))
        with pytest.raises(ValueError):
            observe("dsh", path)


@pytest.mark.parametrize(("host", "valid"), [("dsh", True), ("codex", False)])
def test_transport_counts_host_specific_diagnostics_in_stderr(tmp_path, host, valid):
    import os
    import sys
    from types import SimpleNamespace

    from mindie_bench.runner.process import stream_process

    sink = []
    stderr = tmp_path / "stderr"
    lines = [*WARNINGS, '{"type":"session"}']
    result = stream_process(
        [sys.executable, "-I", "-c", f"import sys; sys.stdin.read(); print(*{lines!r}, sep='\\n')"],
        env=dict(os.environ),
        cwd=tmp_path,
        prompt="hello",
        output=tmp_path / "journal",
        stderr=stderr,
        timeout=5,
        max_bytes=4096,
        consume=lambda event, *_: sink.append(event),
        gateway=SimpleNamespace(
            unknown=False, infrastructure_error=None, stop_reason=None, model_calls=0
        ),
        harness=host,
    )
    if valid:
        assert result.resource_warnings == 2 and not result.errors
        assert sink == [{"type": "session"}]
        assert stderr.read_text().splitlines() == WARNINGS
    else:
        assert result.resource_warnings == 0 and not sink
        assert result.errors[0]["type"] == "JSONDecodeError"
