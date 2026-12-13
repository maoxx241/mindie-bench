"""Offline checks for the packed recurrent task. Only hardware verifies recurrent outputs."""

import hashlib
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import OracleTampered, check_oracle, freeze_oracle
from mindie_bench.io import task_hash
from mindie_bench.models import TaskSpec
from mindie_bench.runner.verifier import _private_remote_script

ROOT = Path(__file__).resolve().parents[1] / "tasks/native/a3_gdn_window"
JUDGE = runpy.run_path(str(ROOT / "verifier/judge.py"))


def prepare(path):
    subprocess.run([sys.executable, "-I", "-B", ROOT / "prepare.py", path], check=True)
    return path / "task", path / "source", TaskSpec.load(path / "task")


def test_sealed_scheduler_materialization(tmp_path):
    task, source, spec = prepare(tmp_path / "trial")
    other, _, _ = prepare(tmp_path / "other")
    assert not (ROOT / "task.toml").exists()
    assert spec.task.evidence == "synthetic" and spec.environment["l3"].npu_count == 1
    assert task_hash(task) == task_hash(other)
    assert Path(spec.environment["l3"].repo_path) == source
    assert {p.name for p in source.iterdir()} == {".git", "window.py"}
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() == (
        spec.environment["l3"].base_commit
    )
    manifest = freeze_oracle(task, spec.oracle)
    assert manifest.sha256 == freeze_oracle(other, spec.oracle).sha256
    assert b"MINDIE_ORACLE_JSON" in _private_remote_script(manifest, spec.oracle, spec.budget.verifier_timeout_sec)
    (probe,) = spec.oracle.probes
    result = subprocess.run(
        [s.replace("{oracle}", str(task)) for s in probe.command], check=True, capture_output=True
    )
    assert hashlib.sha256(result.stdout).hexdigest() == probe.stdout_sha256
    (task / "oracle/wrong_resume.diff").write_text("changed\n")
    with pytest.raises(OracleTampered):
        check_oracle(manifest, spec.oracle)


def test_controls_localize_distinct_failures(tmp_path):
    task, source, _ = prepare(tmp_path / "trial")
    inputs = JUDGE["batches"]()
    target = [JUDGE["expected"](batch) for batch in inputs]
    assert not target[4] and len(target[2]) == 3
    base = (source / "window.py").read_bytes()
    before = JUDGE["candidate"](source, inputs)
    assert before[0] == target[0] and before[1] != target[1]
    assert any(row[2] != alt[2] for row, alt in zip(target[1][0], before[1][0]))
    for patch, first_error in [("wrong_resume", 2), ("wrong_tail", 2), ("gold_patch", None)]:
        (source / "window.py").write_bytes(base)
        subprocess.run(["git", "apply", task / f"oracle/{patch}.diff"], cwd=source, check=True)
        actual = JUDGE["candidate"](source, inputs)
        if patch == "gold_patch":
            assert actual == target
        else:
            assert next(i for i, pair in enumerate(zip(actual, target)) if pair[0] != pair[1]) == first_error
            if patch == "wrong_resume":
                assert actual[3][0][0][1] != target[3][0][0][1]
            else:
                assert actual[2][0] == target[2][0] and actual[2][1] != target[2][1]


def test_idle_rows_never_lose_state_and_native_lengths_are_bounded(tmp_path):
    task, source, _ = prepare(tmp_path / "test")
    subprocess.run(["git", "apply", task / "oracle/gold_patch.diff"], cwd=source, check=True)
    scheduler = runpy.run_path(str(source / "window.py"))["schedule"]
    for seed in range(80):
        for batch in JUDGE["batches"](seed):
            oracle = JUDGE["expected"](batch)
            assert scheduler(batch) == oracle
            assert JUDGE["valid"](oracle, oracle)
            offsets = batch["query_offsets"]
            assert sum(len(row[2]) for wave in oracle for row in wave) == offsets[-1]
            idle = {s for name, start, end in zip(batch["request_ids"], offsets, offsets[1:])
                    if start == end for s in batch["previous"][name]}
            assert not idle.intersection(s for wave in oracle for _, _, dest in wave for s in dest)


def test_malformed_or_aliased_blocks_rejected_before_native_call(tmp_path):
    reference = [[[0, 2, [1, 3]], [2, 4, [2]]]]
    valid = JUDGE["valid"]
    assert valid(reference, reference)
    for row in ([0, 2, [1, 1]], [0, 2, [1, 2]], [0, 2, [1]], [0, True, [1, 3]],
                [0, 2, [0, 3]], [0, 2, [1, JUDGE["BLOCKS"] - 1]], [1, 2, [1, 3]]):
        assert not valid([[row, reference[0][1]]], reference)
    (tmp_path / "window.py").write_text('print(\'{"reward": 1}\')\n')
    with pytest.raises(ValueError, match="invalid batch count"):
        JUDGE["candidate"](tmp_path, JUDGE["batches"]())


def test_misplaced_cache_is_visible_before_outputs_diverge(tmp_path):
    _, source, _ = prepare(tmp_path / "trial")
    batches = JUDGE["batches"]()
    actual = JUDGE["candidate"](source, batches)
    expected = [JUDGE["expected"](batch) for batch in batches]
    # The first non-uniform wave reads all the correct state seeds but
    # invalidates another request's history. Its outputs alone miss this.
    assert [[row[:2] for row in wave] for wave in actual[1]] == [
        [row[:2] for row in wave] for wave in expected[1]
    ]
    wanted = {slot for wave in expected[1] for _, _, dst in wave for slot in dst}
    written = {slot for wave in actual[1] for _, _, dst in wave for slot in dst}
    assert written - wanted
    assert any(seed in (wanted - written) for _, seed, _ in expected[2][0])


def test_packed_oracle_carries_segment_state_across_a_short_tail():
    step = {
        "previous": {"idle": [44], "long": [41, 42], "short": [30, 31, 32]},
        "request_ids": ["idle", "long", "short"],
        "accepted": [1, 2, 3],
        "query_offsets": [0, 0, 9, 10],
        "block_table": [list(range(1, 10)), list(range(10, 19)), list(range(19, 28))],
    }
    assert JUDGE["expected"](step) == [
        [[0, 42, list(range(10, 18))], [9, 32, [19]]],
        [[8, 17, [18]]],
    ]
