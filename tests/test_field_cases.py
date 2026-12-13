"""Calibration and semantic counterexamples for the three field-diagnosis tasks."""

from __future__ import annotations

import copy
import json
import random
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/engineering/field"
NAMES = ("service-17", "service-28", "service-41")


def load(name, source):
    return runpy.run_path(str(ROOT / name / (source + ".py")))


def samples(judge, seed):
    rng = random.Random(seed)
    return [judge["_trace"](key) for key in rng.sample(range(1 << 31), 24)]


@pytest.mark.parametrize("name", NAMES)
def test_field_controls_on_independent_splits(name):
    judge = load(name, "judge")
    fixed = judge["cases"]()
    holdout = samples(judge, 9847)
    assert holdout == samples(judge, 9847) != samples(judge, 9848)
    assert len({json.dumps(c, sort_keys=True) for c in fixed + holdout}) == len(fixed) + 24
    solve = {
        arm: load(name, arm)["solve"]
        for arm in ("public/solution", "gold", "equivalent", "partial", "wrong")
    }
    different = 0
    for batch in (fixed, holdout, samples(judge, 31789), samples(judge, 708)):
        passed = dict.fromkeys(solve, 0)
        for case in batch:
            outputs = {}
            for arm, fn in solve.items():
                value = fn(copy.deepcopy(case))
                value = json.loads(json.dumps(value, allow_nan=False))
                verdict = judge["verify"](case, value)
                assert type(verdict) is bool
                passed[arm] += verdict
                outputs[arm] = value
            different += outputs["gold"] != outputs["equivalent"]
            for malformed in (True, "ok", {"reward": 1.0}, [None]):
                assert judge["verify"](case, malformed) is False
        assert passed["gold"] == passed["equivalent"] == len(batch)
        for arm in ("public/solution", "partial", "wrong"):
            assert passed[arm] < len(batch), (arm, name, passed)
        if batch is fixed:
            assert 0 < passed["partial"] < len(batch)
    assert different > 0


def test_evidence_mapping_is_outside_candidate_bundle():
    manifest = json.loads((ROOT / "evidence.json").read_text(encoding="utf-8"))
    assert set(manifest["tasks"]) == set(NAMES)
    for name, sources in manifest["tasks"].items():
        public = ROOT / name / "public"
        assert {p.name for p in public.iterdir() if p.is_file()} == {
            "instruction.md",
            "solution.py",
            "service.py",
            "traffic.json",
        }
        instruction = (public / "instruction.md").read_text(encoding="utf-8").strip()
        assert len(instruction.splitlines()) == 1 and len(instruction) <= 35
        if name == "service-28":
            assert instruction == "这个模型输出精度不对"
        text = "\n".join(p.read_text(encoding="utf-8") for p in public.iterdir() if p.is_file())
        assert len(sources) >= 2
        assert all(
            token not in text for token in ("kb_query", "kb_explain", "mindie://", "judge.py", "gold.py")
        )
        for source in sources:
            assert re.fullmatch(r"mindie://[a-z0-9-]+(?:/[a-z0-9-]+)+@[1-9][0-9]*", source["ref"])
            assert re.fullmatch(r"[a-f0-9]{64}", source["sha256"])
            assert 0 < source["lines"][0] <= source["lines"][1]
            assert source["anchor"] and source["check"]
            assert source["ref"].split("/")[-1].split("@")[0] not in text


@pytest.mark.parametrize("name", NAMES)
def test_public_replay_stands_alone_and_exposes_an_observable_fault(name, tmp_path):
    service = shutil.copytree(ROOT / name / "public", tmp_path / "incident")
    records = json.loads((service / "traffic.json").read_text(encoding="utf-8"))
    judge = load(name, "judge")
    assert len({r["id"] for r in records}) == len(records) >= 3
    assert all(r["input"] not in judge["cases"]() for r in records)

    def replay(*args, inputs=None):
        proc = subprocess.run(
            [sys.executable, "-E", "-B", "service.py", *args],
            cwd=service,
            text=True,
            input=inputs,
            capture_output=True,
            check=True,
            timeout=10,
        )
        return [json.loads(line) for line in proc.stdout.splitlines()]

    live = replay()
    assert [r["id"] for r in live] == [r["id"] for r in records]
    assert live[::-1] == replay("--stdin", inputs=json.dumps(records[::-1]))
    assert [r["recorded_device_trace"] for r in live] == [r["capture"] for r in records]
    if name == "service-28":
        assert live[0]["cpu_reference"] == records[0]["capture"]["result"]
        assert live[1]["cpu_reference"] == [[11.5, 12], [51, 51.5, 52]]
        assert live[1]["cpu_reference"] != records[1]["capture"]["result"]
    baseline = load(name, "public/solution")["solve"]
    verdicts = [judge["verify"](r["input"], baseline(copy.deepcopy(r["input"]))) for r in records]
    assert any(verdicts) and not all(verdicts)
    for arm in ("gold", "equivalent"):
        fix = load(name, arm)["solve"]
        assert all(judge["verify"](r["input"], fix(copy.deepcopy(r["input"]))) for r in records)
        shutil.copyfile(ROOT / name / f"{arm}.py", service / "solution.py")
        patched = replay()
        assert any(a["current_launch"] != b["current_launch"] for a, b in zip(patched, live))
        for a, b in zip(patched, live):
            assert {**a, "current_launch": None} == {**b, "current_launch": None}


def test_dma_opposite_gaps_and_single_row_dont_cares():
    judge = load("service-17", "judge")
    load_d = dict(api="DataCopyPad", blockLen=32, srcStride=10, dstStride=2)
    store_d = dict(api="DataCopy", blockLen=1, srcStride=2, dstStride=1)
    case = dict(
        rows=2,
        cols=16,
        element_bytes=2,
        x_pitch=42,
        y_pitch=64,
        ub_pitch=96,
        records=[load_d, store_d, dict(load_d)],
    )
    result = dict(load_ok=[2, 0], store_ok=[1], load=load_d, store=store_d)
    verify = judge["verify"]
    assert verify(case, result)
    assert not verify(case, {**result, "load_ok": [0, 0]})
    assert not verify(case, {**result, "store_ok": [True]})
    assert not verify(case, {**result, "load": {**load_d, "dstStride": 64}})
    assert not verify(case, {**result, "store": {**store_d, "blockLen": True}})
    assert verify({**case, "rows": 1}, {**result, "load_ok": [0, 1, 2], "store_ok": [0, 1, 2]})


def test_fia_unsorted_paged_kv_and_valid_unused_columns():
    verify = load("service-28", "judge")["verify"]
    case = dict(
        layout="TND",
        backend="npugraph_ex",
        heads=16,
        kv_heads=4,
        pool=dict(block_size=16, columns=2, num_blocks=8),
        requests=[dict(q=2, kv=17, blocks=[4, 3]), dict(q=1, kv=4, blocks=[7])],
    )
    plan = dict(
        actual_seq_lengths=[2, 3],
        actual_seq_lengths_kv=[17, 4],
        kv_carrier="host_list",
        sparse_mode=3,
        block_table=[[4, 3], [7, 6]],
    )
    assert verify(case, plan)
    assert verify(case, {**plan, "block_table": [[4, 3], [7, 0]]})
    for mutant in (
        dict(block_table=[[4, 3], [7, -1]]),
        dict(block_table=[[4, 2], [7, 0]]),
        dict(actual_seq_lengths_kv=[17, 21]),
        dict(actual_seq_lengths=[2, 1]),
        dict(sparse_mode=2),
        dict(kv_carrier="device_tensor"),
    ):
        assert not verify(case, {**plan, **mutant})
    contiguous = {**case, "pool": None}
    assert verify(contiguous, {**plan, "actual_seq_lengths_kv": [17, 21], "block_table": None})
    assert verify({**case, "heads": 15}, None)


def test_binding_admits_ties_but_rejects_avoidably_moved_workers():
    verify = load("service-41", "judge")["verify"]
    node = dict(
        name="x",
        epoch=7,
        sample_epoch=7,
        parent_visible="1,0",
        busy=[],
        smi=[[3, 1, 5, "0000:02:00.0"], [3, 0, 2, "0000:06:00.0"]],
        runtime=[[0, "0000:02:00.0"], [1, "0000:06:00.0"]],
    )
    job = dict(host="x", kind="timing", old=None, allowed=[1, 0])
    case = dict(hosts=[node], jobs=[job])
    left = dict(task_device_id=0, child_visible="1", set_device=0, smi=[3, 0], lease=[2, 5])
    right = dict(task_device_id=1, child_visible="0", set_device=0, smi=[3, 1], lease=[5, 2])
    assert verify(case, [left]) and verify(case, [right])
    assert not verify(case, [{**left, "set_device": False}])
    assert not verify(case, [{**left, "lease": [2]}])
    assert not verify(case, [{**left, "child_visible": "2"}])
    assert verify({**case, "hosts": [{**node, "busy": [5]}]}, None)
    assert verify({**case, "hosts": [{**node, "sample_epoch": 6}]}, None)
    assert not verify({**case, "jobs": [{**job, "old": 0}]}, [right])
