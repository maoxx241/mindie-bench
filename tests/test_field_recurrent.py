"""The controller observes the first serial mismatch independently of the candidate."""
import copy
import json
import random
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.runner.field import load_incident

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks/engineering/field/service-33"
JUDGE = runpy.run_path(str(CASE / "judge.py"))


def solve(source):
    return runpy.run_path(str(CASE / (source + ".py")))["solve"]


@pytest.mark.parametrize("seed", (1047, 4091, 8817))
def test_recurrent_serial_calibration(seed):
    hidden = [JUDGE["_trace"](i) for i in random.Random(seed).sample(range(1 << 31), 24)]
    fixed = JUDGE["cases"]()
    public = json.loads((CASE / "public/traffic.json").read_bytes())
    assert all(r["event"] not in fixed + hidden for r in public)
    assert len({json.dumps(x, sort_keys=True) for x in fixed + hidden}) == len(fixed + hidden)
    for name in ("public/solution", "wrong", "partial", "gold", "equivalent"):
        f = solve(name)
        for cases in (fixed, hidden):
            correct = sum(JUDGE["verify"](x, f(copy.deepcopy(x))) for x in cases)
            assert (correct == len(cases)) == (name in ("gold", "equivalent"))
            if name == "partial" and cases is fixed:
                assert 0 < correct < len(cases)


def test_draft_trace_replay_is_self_contained(tmp_path):
    incident = load_incident(ROOT, "service-33")
    assert incident.symptom == "开了投机解码之后偶尔输出乱码，关闭就好了。"
    work = tmp_path / "service"
    incident.prepare(work)

    def replay():
        stdout = subprocess.check_output(
            [sys.executable, "-BE", "service.py"], text=True, cwd=work, timeout=10,
        )
        return [json.loads(row) for row in stdout.splitlines()]

    original = replay()
    assert any(r["serial"] != r["live"] for r in original)
    assert any(r["serial"] == r["live"] for r in original)
    shutil.copyfile(CASE / "equivalent.py", work / "solution.py")
    assert all(r["serial"] == r["live"] for r in replay())


def test_recurrent_rejects_zero_tokens_as_padding_and_duplicate_updates():
    cases = JUDGE["cases"]()
    submit = solve("gold")
    verify = JUDGE["verify"]
    for event in cases:
        assert not verify(event, True)
        assert not verify(event, {"updates": []})
        assert not verify(event, {"collective": "participate", "updates": [{}]})
    answer = next(r for r in cases if any(0 in row for row in r["sampled_token_ids"]) and r["num_actual_tokens"])
    changes = submit(answer)
    row = next(item for item in changes["updates"] if 0 in item["tokens"])
    row["tokens"][row["tokens"].index(0)] = False
    assert not verify(answer, changes)
    actual = submit(answer)
    actual["updates"].append(actual["updates"][0])
    assert not verify(answer, actual)
    for field in ("ssm_read", "conv_read", "cache_length"):
        wrong = submit(answer)
        wrong["updates"][0][field] += 1
        assert not verify(answer, wrong)
