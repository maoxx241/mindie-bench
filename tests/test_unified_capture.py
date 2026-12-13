"""End-to-end synthetic engineering trials with real SDK distillation, no inference or publication."""

import json
import os
import sys
from pathlib import Path

import pytest
from conftest import noop_true
from test_parallel_matrix import configure, make_task

from mindie_bench.models import Group, GroupConfig, MCPServer, TerminalStatus
from mindie_bench.runner import orchestrator
from mindie_bench.runner.graded_view import units


def runtime(case, corpus):
    root = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not root:
        pytest.skip("Set MINDIE_BENCH_TEST_AGENT_ROOT to a local MindIE-Agent checkout")
    config = configure(case, corpus)
    config.knowledge_runtime_read_paths = [str(Path(root).resolve(strict=True))]
    config.groups[Group.G3] = GroupConfig(
        mcp_servers={
            "remote": MCPServer(command=str(noop_true()), component="remote-dev"),
            "knowledge": MCPServer(
                command=sys.executable, component="knowledge", env={"PYTHONPATH": root},
                args=["-B", "-m", "mindie_agent", "mcp", "serve", "--surface", "kb", "--host", "codex"],
            ),
        },
    )
    return config


def test_g3_verifies_seed_and_reads_fresh_projected_body_before_heldout_eval(case, corpus):
    config = runtime(case, corpus)
    seed = make_task(case, "seed", "seed")
    evaluation = make_task(case, "heldout", "eval")
    (seed / "instruction.md").write_text("mode=pass\nRepair ACLGraph replay validation.\n")
    output = case["root"] / "g3"
    rows = orchestrator.run_matrix(
        [evaluation, seed], config, tier="l2", groups=[Group.G3], repetitions=2, concurrency=2,
        output=output,
    )
    assert len(rows) == 4
    assert all(r.terminal_status == TerminalStatus.PASS for r in rows)
    assert all(not row.auxiliary_metrics.get("capture") for row in rows if row.task_role == "eval")
    views = []
    for row in rows:
        if row.task_role != "seed":
            continue
        receipt = row.auxiliary_metrics["capture"]
        assert receipt["readback"]["ref"] == receipt["distill"]["ref"]
        assert receipt["origin_tier"] == "local-only" and receipt["model_calls"] == 0
        assert receipt["corpus_lint"]["status"] == "passed"
        assert row.primary_metrics["tokens"]["indexer_small_model_total"] == 0
        view = Path(row.artifacts["captured_corpus"])
        views.append(view)
        assert "unit-origin" not in units(view)
        assert len(units(view)) == 3
        [evaluation] = [r for r in rows if r.repetition == row.repetition and r.task_role == "eval"]
        assert evaluation.environment_fingerprint["corpus_view_sha256"] == row.auxiliary_metrics["captured_corpus_sha256"]
        assert not any(key in json.dumps(receipt) for key in ("gold_patch", "oracle/", "verifier/test.sh"))
    assert len(set(views)) == 2
    assert len(units(corpus[0])) == 3
    assert json.loads((output / "summary.json").read_text())["l2/synthetic/G3"]["attempts"] == 2


def test_capture_block_keeps_verified_business_result_and_blocks_eval(case, corpus):
    config = configure(case, corpus)
    config.groups[Group.G3] = GroupConfig(mcp_servers={
        "remote": MCPServer(command=str(noop_true()), component="remote-dev"),
        "knowledge": MCPServer(command=str(noop_true()), component="knowledge"),
    })
    seed = make_task(case, "seed", "seed")
    evaluation = make_task(case, "heldout", "eval")
    output = case["root"] / "g3"
    with pytest.raises(RuntimeError, match="seed prerequisites failed"):
        orchestrator.run_matrix([seed, evaluation], config, tier="l2", groups=[Group.G3], repetitions=1,
                                concurrency=1, output=output)
    [path] = list(output.glob("*/trial_receipt.json"))
    receipt = json.loads(path.read_text())
    assert receipt["terminal_status"] == "completed_pass"
    assert receipt["primary_metrics"]["reward"] == 1
    assert receipt["auxiliary_metrics"]["capture"]["status"] == "failed"
    assert receipt["auxiliary_metrics"]["capture_model_calls"] == 0
    assert receipt["auxiliary_metrics"]["metrics_incomplete"] is True
    accounting = json.loads((output / "matrix_accounting.json").read_text())
    assert accounting["blocked_count"] == 1 and accounting["missing_count"] == 0
