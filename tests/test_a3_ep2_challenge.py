"""Offline invariants only. A real two-card HCCL run is required for hardware evidence."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import OracleTampered, check_oracle, freeze_oracle
from mindie_bench.io import task_hash
from mindie_bench.models import TaskSpec
from mindie_bench.runner.verifier import _private_remote_script

RECIPE = Path(__file__).resolve().parents[1] / "tasks/distributed/a3_ep2"
JUDGE = runpy.run_path(str(RECIPE / "verifier/judge.py"))


def _materialize(root):
    subprocess.run([sys.executable, "-I", "-B", str(RECIPE / "prepare.py"), str(root)], check=True)
    task = root / "task"
    return task, TaskSpec.load(task)


def test_isolated_synthetic_task_is_reproducible_and_uses_external_oracle(tmp_path):
    root, task = _materialize(tmp_path / "one")
    other, other_task = _materialize(tmp_path / "two")
    assert not (RECIPE / "task.toml").exists()
    assert task.task.evidence == "synthetic"
    assert task.environment["l3"].base_commit == other_task.environment["l3"].base_commit
    assert task_hash(root) == task_hash(other)
    source = Path(task.environment["l3"].repo_path)
    assert {p.name for p in source.iterdir()} == {".git", "route.py"}
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() == (
        task.environment["l3"].base_commit
    )
    manifest = freeze_oracle(root, task.oracle)
    assert manifest.sha256 == freeze_oracle(other, other_task.oracle).sha256
    script = _private_remote_script(manifest, task.oracle, task.budget.verifier_timeout_sec)
    assert b"MINDIE_ORACLE_JSON" in script
    (probe,) = task.oracle.probes
    proc = subprocess.run(
        [s.replace("{oracle}", str(root)) for s in probe.command], check=True, capture_output=True
    )
    assert hashlib.sha256(proc.stdout).hexdigest() == probe.stdout_sha256
    (root / "verifier/worker.py").write_text("# modified\n", encoding="utf-8")
    with pytest.raises(OracleTampered):
        check_oracle(manifest, task.oracle)


def test_planner_distinguishes_base_gold_and_wrong_inverse(tmp_path):
    root, task = _materialize(tmp_path / "ep2")
    source = Path(task.environment["l3"].repo_path)
    batch = JUDGE["cases"]()
    assert {rank for case in batch for rank in (0, 1) if not case["routes"][rank]} == {0, 1}
    assert any(len(set(case["owners"][e] for e in routes[i:i+2])) == 1
               for case in batch for routes in case["routes"] for i in range(0, len(routes), 2))
    reference = [JUDGE["oracle"](case) for case in batch]
    assert any(-1 in plan["restore"] for pair in reference for plan in pair)
    requests = [[JUDGE["request"](case, r) for case in batch] for r in (0, 1)]

    def collect():
        return [list(pair) for pair in zip(*(JUDGE["candidate"](source, req) for req in requests))]

    before = collect()
    assert before != reference
    subprocess.run(["git", "apply", str(root / "oracle/gold_patch.diff")], cwd=source, check=True)
    assert collect() == reference
    planner = source / "route.py"
    text = planner.read_text(encoding="utf-8")
    planner.write_text(text.replace("restore[route] = base + position", "restore[route] = -1"))
    assert collect() != reference
    planner.write_text('print(\'{"reward": 1.0}\')\n')
    with pytest.raises(ValueError, match="wrong number"):
        collect()


def test_placement_requires_two_distinct_cards_in_visible_order():
    mapping = "0 0 0 0 Ascend910\n0 1 1 1 Ascend910\n1 0 2 2 Ascend910\n"
    assert [r["card"] for r in JUDGE["placement"](mapping, "2,0")] == [1, 0]
    for mask in ("0,1", "0,0", "0", "", "0,4"):
        with pytest.raises(RuntimeError):
            JUDGE["placement"](mapping, mask)
    with pytest.raises(RuntimeError):
        JUDGE["placement"](mapping + mapping, "2,0")


def test_rank_evidence_cannot_be_promoted_by_missing_or_duplicate_rows():
    topology = [{"phy": 0}, {"phy": 2}]
    batch = [{"owners": [0, 1], "routes": [[0, 1], [1, 0]], "width": 2}]
    rows = [dict(rank=i, phy=2*i, device=i, backend="hccl", world_size=2, sku="Ascend910_9362",
                 steps=[dict(step=0, collectives=2, experts=[i], tokens=1, routes_match=True, output_match=True,
                             wire_rows=4, max_abs_error=0.0, dispatch_tx=str(i)*64, dispatch_rx=str(1-i)*64,
                             combine_tx=str(i+2)*64, combine_rx=str(3-i)*64)])
            for i in range(2)]
    validate = JUDGE["validate_rows"]
    assert validate(rows, topology, batch)
    for changed in (
        rows[:1], [rows[0], rows[0]], [rows[0], dict(rows[1], backend="gloo")],
        [rows[0], dict(rows[1], sku="Ascend910_9599")],
    ):
        with pytest.raises(RuntimeError):
            validate(changed, topology, batch)
    altered = json.loads(json.dumps(rows))
    altered[1]["steps"][0]["output_match"] = False
    assert not validate(altered, topology, batch)
    altered[1]["steps"][0]["collectives"] = 1
    with pytest.raises(RuntimeError):
        validate(altered, topology, batch)
    altered = json.loads(json.dumps(rows))
    altered[0]["steps"][0]["dispatch_rx"] = "e" * 64
    with pytest.raises(RuntimeError, match="rank-to-rank"):
        validate(altered, topology, batch)


def test_primary_capacity_and_turn_continuity_for_asymmetric_queues(tmp_path):
    from itertools import product

    root, task = _materialize(tmp_path / "priority")
    source = Path(task.environment["l3"].repo_path)
    subprocess.run(["git", "apply", str(root / "oracle/gold_patch.diff")], cwd=source, check=True)
    plan = runpy.run_path(str(source / "route.py"))["plan"]
    for step, capacity in product((0, 1), (1, 2, 3, 5)):
        for p0, s0, p1, s1 in product(range(4), repeat=4):
            batch = dict(
                step=step, owners=[1, 0], capacity=[capacity, capacity], width=capacity + 1,
                routes=[[0, 1] * p0 + [1, 0] * s0, [1, 0] * s1 + [0, 1] * p1],
            )
            expected = JUDGE["oracle"](batch)
            for rank in (0, 1):
                assert plan(JUDGE["request"](batch, rank)) == expected[rank]


@pytest.mark.parametrize("name", ["wrong_inverse", "wrong_capacity"])
def test_wrong_patch_produces_a_well_formed_but_incorrect_wire_plan(name, tmp_path):
    root, task = _materialize(tmp_path / "negative")
    source = Path(task.environment["l3"].repo_path)
    subprocess.run(["git", "apply", str(root / f"oracle/{name}.diff")], cwd=source, check=True)
    cases = JUDGE["cases"]()
    for rank in (0, 1):
        wanted = [JUDGE["oracle"](case)[rank] for case in cases]
        got = JUDGE["candidate"](source, [JUDGE["request"](case, rank) for case in cases])
        assert any(a["restore"] != b["restore"] for a, b in zip(wanted, got))
        assert all(a["pack"] == b["pack"] for a, b in zip(wanted, got)) == (name == "wrong_inverse")
