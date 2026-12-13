"""Offline controls for the unified retrieval controller and its denominators."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from mindie_bench.cli import parser
from mindie_bench.evaluation import retrieval
from mindie_bench.evaluation.retrieval import evaluate_retrieval, latency_summary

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


def inputs():
    manifest = json.loads((SUITE / "unified-targets.json").read_bytes(), object_pairs_hook=retrieval._unique)
    prompts = json.loads((SUITE / "unified-prompts.json").read_bytes(), object_pairs_hook=retrieval._unique)
    return manifest, prompts, retrieval._public(SUITE)


def test_originals_are_literal_and_deduplicated_without_an_answer_for_ambiguous_queries():
    manifest, prompts, public = inputs()
    assert prompts == {k: record["prompt"] for k, record in public.items()}
    plan = retrieval._plan(manifest, prompts, public)
    raw = {row["query"]: row for row in plan["original"]}
    assert len(raw) == len(plan["original"]) == len(set(prompts.values()))
    precision = raw["这个模型输出精度不对"]
    assert set(precision["instance_ids"]) == {k for k, t in prompts.items() if t == precision["query"]}
    assert len(precision["instance_ids"]) > 1
    for row in raw.values():
        if len(row["instance_ids"]) > 1:
            assert row["scope"] == "ambiguous"
            assert row["targets"] == []
    observed = plan["with_observations"]
    assert len(observed) == len(public)
    assert {row["instance_ids"][0] for row in observed} == public.keys()
    for row, task in zip(observed, manifest["tasks"], strict=True):
        assert row["query"] == prompts[task["instance_id"]] + "\n" + task["observations"]
        assert row["targets"] == [target["unit_id"] for target in task["targets"]]


def test_duplicate_json_key_is_not_last_writer_wins():
    with pytest.raises(ValueError, match="duplicate"):
        json.loads('{"case":"a","case":"b"}', object_pairs_hook=retrieval._unique)


@pytest.mark.parametrize("fault", [
    "missing", "duplicate", "drift", "public_sha256", "observations", "observed_sha256",
    "targets", "reason", "scope", "unsupported", "duplicate_unit",
])
def test_label_drift_cannot_change_the_cohort(fault):
    manifest, prompts, public = inputs()
    task = next(t for t in manifest["tasks"] if t["scope"] == "direct")
    key = task["instance_id"]
    if fault == "missing":
        del prompts[key]
    elif fault == "duplicate":
        manifest["tasks"].append(task)
    elif fault == "drift":
        prompts[key] += " changed"
        task["prompt_sha256"] = hashlib.sha256(prompts[key].encode()).hexdigest()
    elif fault == "unsupported":
        task["scope"] = "unlabelled"
    elif fault == "duplicate_unit":
        task["targets"].append(task["targets"][0])
    else:
        task[fault] = {"targets": [], "public_sha256": {}, "scope": "unknown"}.get(fault, "")
    with pytest.raises(ValueError):
        retrieval._plan(manifest, prompts, public)


@pytest.mark.parametrize("fault", ["inventory", "passage", "document", "corpus", "condition"])
def test_require_literal_body_evidence_and_one_conflict(tmp_path, fault):
    path = tmp_path / "corpora/nodes/unit-a.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\ntitle: not evidence\n---\nsource body\n", encoding="utf-8")
    target = dict(unit_id=path.stem, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  evidence="source body")
    control = dict(unit_id=path.stem, conditions={"soc": "A3"}, conflict={"soc": "A5"})
    manifest = dict(corpus_sha256="d" * 64, corpus_revision="a" * 40, snapshot="sha256:" + "c" * 64,
                    documents=1, tasks=[dict(targets=[target])], applicability=[control])
    identity = {"corpus_sha256": manifest["corpus_sha256"]}
    assert retrieval._verify_evidence(tmp_path, manifest, identity) == {path.stem}
    if fault == "inventory":
        manifest["documents"] += 1
    elif fault == "passage":
        target["evidence"] = "not evidence"
    elif fault == "document":
        path.write_text(path.read_text() + "extra")
    elif fault == "corpus":
        identity["corpus_sha256"] = "b" * 64
    else:
        control["conflict"] = control["conditions"]
    with pytest.raises(ValueError):
        retrieval._verify_evidence(tmp_path, manifest, identity)


def sample(case, candidates, scope="direct", targets=("a", "b")):
    return dict(
        query_sha256=case, instance_ids=[case], scope=scope, targets=list(targets),
        query_sec=0.01, query_estimated_tokens=2, naive_top5=[], top5=candidates,
        explanations=[
            dict(unit_id=uid, states=["matched"], ready=True, delivered=True, budget_excluded=False,
                 estimated_tokens=3, minimum_tokens=2, seconds=0.02)
            for uid in candidates
        ],
    )


def score(row):
    expected = {k: row[k] for k in ("query_sha256", "instance_ids", "scope", "targets")}
    raw = {k: v for k, v in row.items() if k not in ("instance_ids", "scope", "targets")}
    return retrieval._score(raw, expected, {"a", "b", "c"})


def test_equivalent_evidence_scores_once_and_unrelated_success_never_counts():
    hit = score(sample("one", ["c", "b", "a"]))
    lost = sample("two", ["c", "a"])
    lost["explanations"][1].update(delivered=False, ready=False, budget_excluded=True)
    body_miss = score(lost)
    miss = score(sample("three", ["c"]))
    unknown = score(sample("four", ["b"], "unlabelled", ()))
    ambiguous = score(sample("five", ["a"], "ambiguous", ()))
    assert hit["rank"] == 2 and hit["explained"] and hit["ready"]
    assert body_miss["rank"] == 2 and not body_miss["explained"] and not body_miss["ready"]
    assert not miss["explained"] and not miss["ready"]
    unresolved = sample("unknown_conditions", ["b"])
    unresolved["explanations"][0]["states"] = ["unknown"]
    assert not score(unresolved)["ready"]
    assert unknown["explained"] is None and ambiguous["ready"] is None
    summary = retrieval._metrics([hit, body_miss, miss, unknown, ambiguous])
    assert summary["direct"]["knowledge"] == dict(n=3, hit1=0, hit3=2, hit5=2, mrr5=0.3333)
    assert summary["direct"]["explained"] == summary["direct"]["ready"] == 1
    assert summary["unlabelled"] == summary["ambiguous"] == 1
    assert summary["adjacent"]["knowledge"]["mrr5"] is None
    assert summary["query_estimated_tokens"] == 10 and summary["explain_estimated_tokens"] == 24
    assert summary["body_delivery"] == dict(attempts=8, exact=7, budget_excluded=1)
    observed = [score(sample("one", [])), score(sample("two", ["a"])), score(sample("three", ["b"]))]
    paired = retrieval._paired([hit, body_miss, miss, unknown, ambiguous], observed)
    assert paired["direct"] == dict(n=3, both=1, gained=1, lost=1, neither=0)


@pytest.mark.parametrize("fault", [
    "snapshot", "query_engine_sha256", "documents", "query_sha256", "extra", "duplicate", "unknown",
    "explanations", "seconds", "estimated_tokens", "minimum_tokens", "budget_excluded", "control",
])
def test_bad_measurements_fail_closed(fault):
    plan = {"original": [sample("q", ["a"])], "with_observations": [sample("q", [])]}
    plan["with_observations"][0]["query_sha256"] = "r"
    rows = [
        {k: v for k, v in row.items() if k not in ("instance_ids", "scope", "targets")}
        for group in plan.values() for row in group
    ]
    manifest = dict(snapshot="snapshot", corpus_revision="agent", applicability=[])
    identity = {"query_engine_sha256": "engine"}
    raw = dict(**identity, snapshot="snapshot", documents=2, rows=rows, applicability=[])
    retrieval._report(raw, manifest, identity, plan, {"a", "b"})
    if fault in ("snapshot", "query_engine_sha256", "documents"):
        raw[fault] = "different"
    elif fault == "query_sha256":
        rows[0]["query_sha256"] = "r"
    elif fault == "extra":
        rows.append(rows[0])
    elif fault in ("duplicate", "unknown"):
        rows[0]["top5"].append("a" if fault == "duplicate" else "other")
    elif fault == "explanations":
        rows[0]["explanations"].clear()
    elif fault == "budget_excluded":
        rows[0]["explanations"][0]["budget_excluded"] = True
    elif fault == "control":
        raw["applicability"].append({})
    else:
        rows[0]["explanations"][0][fault] = -1
    with pytest.raises(ValueError):
        retrieval._report(raw, manifest, identity, plan, {"a", "b"})


def test_real_unified_engine_query_explanation_and_controls(tmp_path):
    agent = os.environ.get("MINDIE_BENCH_TEST_AGENT_ROOT")
    if not agent:
        pytest.skip("set MINDIE_BENCH_TEST_AGENT_ROOT for a real unified-engine run")
    result = evaluate_retrieval(Path(agent), SUITE, tmp_path / "result")
    manifest, prompts, public = inputs()
    assert json.loads((tmp_path / "result/report.json").read_text()) == result
    assert result["snapshot"] == manifest["snapshot"]
    assert result["corpus_sha256"] == manifest["corpus_sha256"]
    assert result["query_latency"]["samples"] == len(set(prompts.values())) + len(public)
    assert result["query_engine_sha256"] == hashlib.sha256(
        (Path(agent) / "mindie_agent/knowledge/query_engine.py").read_bytes()
    ).hexdigest()
    assert len(result["applicability"]) == 3 * len(manifest["applicability"])
    assert all(c["passed"] for c in result["applicability"])
    for arm, metrics in result["metrics"].items():
        assert metrics["queries"] == len(result["records"][arm])
        assert metrics["queries"] == (
            metrics["ambiguous"] + metrics["unlabelled"]
            + sum(metrics[scope]["knowledge"]["n"] for scope in ("direct", "adjacent"))
        )
        assert metrics["query_estimated_tokens"] > 0 and metrics["explain_estimated_tokens"] > 0
    assert any(item["delivered"] for rows in result["records"].values() for row in rows
               for item in row["explanations"])
