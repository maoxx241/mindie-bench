"""The held-out layer must agree numerically with independent per-request attention."""

from __future__ import annotations

import json
import os
import random
import runpy
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from mindie_bench.io import sha256_file
from mindie_bench.runner.field import PUBLIC, load_incident

ROOT = Path(__file__).resolve().parents[1]
TASK = "service-39"
CASE = ROOT / "benchmarks/engineering/field" / TASK
JUDGE = runpy.run_path(str(CASE / "judge.py"))
VERIFY = JUDGE["verify"]
ARMS = ("public/solution", "gold", "equivalent", "partial", "wrong")
CPU = os.environ.get("MINDIE_BENCH_CPU_PYTHON")
ISOLATED = sys.platform == "darwin" or (sys.platform == "linux" and shutil.which("bwrap"))


def solver(arm):
    return runpy.run_path(str(CASE / f"{arm}.py"))["solve"]


def probes():
    return json.loads((CASE / "public/traffic.json").read_bytes())


def test_fresh_probe_preserves_blind_prompt_and_independent_reference(tmp_path):
    incident = load_incident(ROOT, TASK)
    work = tmp_path / "stage"
    incident.prepare(work)
    assert {p.name for p in work.iterdir()} == set(PUBLIC)
    assert incident.prompt(work, 900).split("</environment>\n\n")[1] == "这个模型输出精度不对"
    public = "\n".join((work / name).read_text(encoding="utf-8") for name in PUBLIC)
    evidence = json.loads((CASE / "evidence.json").read_bytes())
    assert not any(s in public for s in ("golden(", "judge.py", "kb_query", "mindie://", evidence["revision"]))
    calibration = runpy.run_path(str(CASE / "check_serial.py"))
    sources = evidence["tasks"][TASK]
    assert sources[0]["sha256"] == calibration["REFERENCE_SHA"]
    assert all(len(bytes.fromhex(item["sha256"])) == 32 for item in sources)
    with pytest.raises(ValueError, match="wrong upstream reference"):
        calibration["pinned_golden"](work / "solution.py", None)

    def replay(*args, stdin=None):
        cmd = [sys.executable, "-BE", "service.py", *args]
        out = subprocess.check_output(cmd, input=stdin, cwd=work, text=True, timeout=10)
        return [json.loads(line) for line in out.splitlines()]

    rows = probes()
    assert len({r["id"] for r in rows}) == len(rows) == 5
    original = replay()
    assert original[::-1] == replay("--stdin", stdin=json.dumps(rows[::-1]))
    assert all(VERIFY(row["input"], row["serial"]) for row in rows)
    assert [r["serial"] for r in original] == [r["serial"] for r in rows]
    assert sum(max(r["max_abs"]) <= 1e-5 for r in original) == 1
    # Blinding requires independent probes. Both valid solvers and the near miss fit the public samples.
    for arm in ("gold", "equivalent", "partial"):
        shutil.copyfile(CASE / f"{arm}.py", work / "solution.py")
        assert all(max(r["max_abs"]) <= 1e-5 for r in replay())


@pytest.mark.parametrize("seed", (23911, 79433, 254391))
def test_numeric_controls_and_private_streams(seed):
    fixed = JUDGE["cases"]()
    hidden = [JUDGE["_trace"](i) for i in random.Random(seed).sample(range(1 << 31), 24)]
    all_inputs = fixed + hidden + [p["input"] for p in probes()]
    assert len({json.dumps(p, sort_keys=True) for p in all_inputs}) == 12 + 24 + 5
    counts = {}
    for name in ARMS:
        solve = solver(name)
        counts[name] = [sum(VERIFY(p, solve(deepcopy(p))) for p in split) for split in (fixed, hidden)]
    assert counts["gold"] == counts["equivalent"] == [12, 24]
    assert counts["public/solution"][0] == 2
    assert counts["wrong"] == [0, 0]
    assert counts["partial"][0] == 10
    assert 0 < counts["partial"][1] < 24


def test_request_visibility_shared_prefix_and_mask_edges():
    p = JUDGE["_batch"](971, [1, 3], [7, 8], [[0, 0], [0, 1]], shared=True, dim=3, kv=2)
    assert p["block_table"][0][0] == p["block_table"][1][0]
    solve = solver("gold")
    out = solve(p)
    assert out[0][0] == out[1][0] and out[0][1:] != out[1][1:]
    assert VERIFY(p, out)
    # Move only a future value in the second request. The first request and earlier
    # causal queries must remain invariant. The other call excluded that slot entirely.
    alternate = deepcopy(p)
    slot = alternate["value_cache"][p["block_table"][1][1]][3]
    for head in slot:
        head[0] = 1.25
    revised = solve(alternate)
    assert revised[0][:-1] == out[0][:-1] and revised[0][-1] != out[0][-1]
    assert revised[1] == out[1]
    assert VERIFY(alternate, revised)
    assert not VERIFY(p, [out[0], out[0]])


def test_numeric_shape_precision_and_physical_page_order():
    p = JUDGE["cases"]()[5]
    out = solver("equivalent")(p)
    for bad in (False, {}, [], out[:-1], [row[1:] for row in out]):
        assert not VERIFY(p, bad)
    for bad in (False, None, "0", 10**500, float("inf"), float("nan"), out[0][0][0][0] + 2e-5):
        changed = deepcopy(out)
        changed[0][0][0][0] = bad
        assert not VERIFY(p, changed)
    other = deepcopy(p)
    for name in ("key_cache", "value_cache"):
        other[name].reverse()
    other["block_table"] = [[len(p["key_cache"]) - 1 - b for b in row] for row in p["block_table"]]
    assert VERIFY(other, out)
    # A cache page can be reassigned without changing the logical head or token order.
    other["layout_kv"] = "PA_BBND"
    for name in ("key_cache", "value_cache"):
        other[name] = [list(map(list, zip(*page, strict=True))) for page in other[name]]
    assert VERIFY(other, out)
    assert VERIFY(p, solver("equivalent")(other))


@pytest.mark.skipif(not ISOLATED or not CPU, reason="requires CPU worker and planner isolation")
@pytest.mark.parametrize("arm", ARMS)
def test_fresh_external_controls(arm, tmp_path):
    incident = load_incident(ROOT, TASK)
    work = tmp_path / "session"
    incident.prepare(work)
    shutil.copyfile(CASE / f"{arm}.py", work / "solution.py")
    submission = tmp_path / "sealed"
    submission.mkdir()
    digest = incident.submit(work, submission / "solution.py")
    script = ROOT / "tasks/cpu_challenges/judge.py"
    receipt = tmp_path / "proof.json"
    key = tmp_path / "private"
    key.write_bytes(bytes(range(32)))
    key.chmod(0o600)
    proc = subprocess.run(
        [CPU, "-IB", script, "--task", f"field/{TASK}", "--workspace", submission, "--report", receipt,
         "--seed-file", key, "--oracle-sha256", incident.oracle],
        capture_output=True, text=True, timeout=30,
    )
    expected = arm in ("gold", "equivalent")
    assert proc.returncode == int(not expected), proc.stderr
    proof = json.loads(receipt.read_bytes())
    assert proof["npu_runs"] == 0 and proof["physical_evidence"] is False
    assert proof["result"]["validation_scope"] == "cpu_engineering_correctness"
    assert proof["terminal_status"] == ("completed_pass" if expected else "completed_fail")
    assert proof["source_sha256"] == digest == sha256_file(CASE / f"{arm}.py")
    assert proof["oracle_sha256"] == incident.oracle and proof["judge_sha256"] == incident.judge
    assert proof["seed_sha256"] == sha256_file(key)
    for section, size in (("regression", 12), ("holdout", 24)):
        metrics = proof["metrics"][section]
        assert metrics["count"] == size and metrics["passed"] is expected
