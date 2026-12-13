"""Offline controls for the unified retrieval controller and its denominators."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from mindie_bench.cli import parser
from mindie_bench.evaluation.retrieval import _validate, evaluate_retrieval, latency_summary

SUITE = Path(__file__).resolve().parents[1] / "benchmarks/retrieval"


def test_latency_excludes_unsubstantiated_percentiles():
    assert latency_summary([])["mean_sec"] is None
    small = latency_summary([0.004, 0.009])
    assert small["p50_sec"] == pytest.approx(0.0065)
    assert small["p95_sec"] is None
    assert latency_summary(list(range(20)))["p95_sec"] == pytest.approx(18.05)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -0.1, True])
def test_bad_timer_cannot_raise_or_lower_a_rate(bad):
    with pytest.raises(ValueError, match="duration"):
        latency_summary([bad])


def test_one_unified_source_and_frozen_suite_are_required(tmp_path):
    opts = ["component-retrieval", "--agent-root", "agent", "--suite", str(SUITE), "--output", "new"]
    assert parser().parse_args(opts).suite == SUITE
    for old in ("--corpus", "--labels", "--k"):
        with pytest.raises(SystemExit):
            parser().parse_args([*opts, old, "1"])
    with pytest.raises(ValueError, match="unified"):
        evaluate_retrieval(tmp_path, SUITE, tmp_path.parent / "result")


def test_reports_never_overwrite_inputs_or_existing_output(tmp_path):
    occupied = tmp_path / "existing"
    occupied.mkdir()
    for output in (occupied, tmp_path / "nested", SUITE / "results"):
        with pytest.raises(ValueError, match="fresh"):
            evaluate_retrieval(tmp_path, SUITE, output)


def measurement():
    manifest = json.loads((SUITE / "unified-targets.json").read_bytes())
    rows = [
        dict(instance_id=t["instance_id"], scope=t["scope"], target=t["target"],
             query_sha256=t["prompt_sha256"], top5=["unit"], explain_sec=[0.10])
        for t in manifest["tasks"] if "target" in t
    ]
    variants = ("original", "dev_context", "dev_tokens", "check_model_len", "check_context")
    return manifest, dict(
        snapshot=manifest["snapshot"], query_engine_sha256="abc",
        unlabelled=[x["instance_id"] for x in manifest["tasks"] if x["scope"] == "unlabelled"],
        records={key: [r.copy() for r in rows] for key in variants},
        metrics=dict.fromkeys(variants), applicability=[{} for _ in range(9)], codes=[{} for _ in range(10)],
    )


@pytest.mark.parametrize("fault", [
    "snapshot", "query_engine_sha256", "unlabelled", "variant", "duplicate", "target", "query_sha256",
    "explain_sec", "applicability", "codes",
])
def test_incomplete_or_unbound_rows_are_rejected(fault):
    manifest, report = measurement()
    identity = {"query_engine_sha256": "abc"}
    _validate(report, manifest, identity)
    rows = report["records"]["original"]
    if fault in {"unlabelled", "codes", "applicability"}:
        report[fault].pop()
    elif fault in {"snapshot", "query_engine_sha256"}:
        report[fault] = "different"
    elif fault == "variant":
        del report["records"]["dev_tokens"]
    elif fault == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[0][fault] = [] if fault == "explain_sec" else "different"
    with pytest.raises(ValueError):
        _validate(report, manifest, identity)


def test_real_unified_engine_query_explanation_and_controls(tmp_path):
    agent = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not agent:
        pytest.skip("set MINDIE_BENCH_TEST_AGENT_ROOT for a real unified-engine run")
    result = evaluate_retrieval(Path(agent), SUITE, tmp_path / "result")
    assert json.loads((tmp_path / "result/report.json").read_text()) == result
    assert result["query_latency"]["samples"] == 70
    assert result["metrics"]["original"]["labelled"]["knowledge"]["n"] == 14
    assert result["query_engine_sha256"] == hashlib.sha256(
        (Path(agent) / "mindie_agent/knowledge/query_engine.py").read_bytes()
    ).hexdigest()
    assert all(c["passed"] for c in result["applicability"])
    assert all(c["top_contains_code"] for c in result["codes"])
