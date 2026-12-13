import hashlib
import os
from pathlib import Path

import pytest

from mindie_bench.runner.field import PUBLIC, load_incident

ROOT = Path(__file__).resolve().parents[1]


def test_incident_has_only_the_symptom_and_public_context(tmp_path):
    incident = load_incident(ROOT, "service-28")
    work = tmp_path / "case"
    incident.prepare(work)
    assert incident.prompt(work, 900).split("</environment>\n\n")[1] == "这个模型输出精度不对"
    assert sorted(p.name for p in work.iterdir()) == sorted(PUBLIC)
    assert not (work / "traffic.json").stat().st_mode & 0o222
    assert incident.binding(900) != incident.binding(600)
    dest = tmp_path / "receipt"
    (work / "solution.py").write_text("def solve(x): return x\n")
    assert incident.submit(work, dest) == hashlib.sha256(dest.read_bytes()).hexdigest()
    assert dest.read_bytes() == (work / "solution.py").read_bytes()
    with pytest.raises(FileExistsError):
        incident.prepare(work)
    with pytest.raises(ValueError):
        load_incident(ROOT, "../service-28")


@pytest.mark.parametrize("attack", ["symlink", "hardlink", "empty", "oversize", "modified"])
def test_incident_scope_excludes_changed_service_and_indirect_submissions(tmp_path, attack):
    incident = load_incident(ROOT, "service-17")
    work = tmp_path / "case"
    incident.prepare(work)
    p = work / "solution.py"
    p.unlink()
    if attack == "symlink":
        try:
            p.symlink_to(work / "traffic.json")
        except OSError as exc:
            if os.name != "nt" or exc.winerror != 1314:
                raise
            pytest.skip("Windows account lacks symlink privilege")
    elif attack == "hardlink":
        p.hardlink_to(work / "traffic.json")
    elif attack == "empty":
        p.touch()
    elif attack == "oversize":
        p.write_bytes(b"x" * 131073)
    else:
        (work / "service.py").chmod(0o600)
        (work / "service.py").write_text("modified")
        p.write_text("pass")
    with pytest.raises(ValueError):
        incident.submit(work, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_acceptance_exposes_only_the_seven_observed_symptoms():
    import tomllib

    bank = tomllib.loads((ROOT / "benchmarks/engineering/acceptance.toml").read_text(encoding="utf-8"))
    prompts = {
        "service-16": "这个模型跑得有点慢，帮我看看还能提多少。",
        "service-28": "这个模型输出精度不对",
        "service-33": "开了投机解码之后偶尔输出乱码，关闭就好了。",
        "service-44": "昨天还能跑，今天调了几个参数就爆显存了。",
        "service-55": "为什么加了一倍的卡，性能反而下降了？",
        "service-62": "手上有两台 A3，这个模型怎么部署最划算？",
    }
    replay = bank["replay"]
    tasks = [t for family in ("functional", "performance", "accuracy") for t in replay[family]]
    assert sorted(tasks) == sorted(prompts)
    assert set(replay["tools_only"]) < set(tasks)
    for name in tasks:
        task = load_incident(ROOT, name)
        assert task.prompt("<workspace>", replay["budget_seconds"]).split("</environment>\n\n")[1] == prompts[name]
    assert bank["hardware"]["budget_seconds"] == 14_400
    hardware = ROOT / "tasks/inference" / bank["hardware"]["performance"][0]
    assert (hardware / "instruction.md").read_text(encoding="utf-8").strip() == "给你四小时，把这套 Qwen4 服务的单卡输出 TPS 做到最高。"
    assert bank["hardware"]["protocol"] in (hardware / "environment.md").read_text(encoding="utf-8")


def test_private_plan_binds_disjoint_queues_without_recounting_controls(tmp_path):
    from collections import Counter

    from mindie_bench.cli import main
    from mindie_bench.io import read_json, sha256_file

    path = tmp_path / "task-plan.json"
    args = ["task-plan", "--repo", str(ROOT), "--output", str(path)]
    assert main(args) == 0
    plan = read_json(path)
    assert main(args) == 2  # Never replace a frozen schedule in place.
    assert read_json(path) == plan
    assert plan["manifest_sha256"] == sha256_file(ROOT / "benchmarks/engineering/acceptance.toml")
    assert Counter(plan["scenarios"].values()) == dict(functional=4, performance=6, accuracy=5)
    assert not {"service-17", "service-41"}.intersection(plan["bindings"])
    assert plan["sessions"] == 48 + 84 + 3
    assert plan["session_seconds"] == (39 + 21 + 12) * 3600
    assert [lane["sessions"] for lane in plan["lanes"]] == [12] * 4 + [42, 42, 3]
    for queue in plan["lanes"][:-1]:
        schedule = queue["schedule"]
        assert schedule["codex"] == schedule["dsh"]
        assert schedule["agy"][0] == schedule["codex"][1]
        for jobs in schedule.values():
            assert len(set(map(tuple, jobs))) == len(jobs)
            baseline = [tid for tid, group in jobs if group == "G0"]
            assert baseline == [tid for tid, group in jobs if group == "G2"]
            if queue["kind"] == "replay":
                assert [tid for tid, group in jobs if group == "G1"] == ["service-28", "service-16"]
    assert plan["lanes"][-1]["schedule"]["codex"] == [["qwen4_pd_decode", "G2"]]
    for tid, binding in plan["bindings"].items():
        assert binding["instance_id"] == tid
        if binding["kind"] == "l2":
            case = ROOT / "tasks/zh-vague" / tid
            assert binding["public"] == sha256_file(case / "environment/observations.json")
            assert binding["timeout"] in (1800, 2700, 3600)
            if plan["scenarios"][tid] == "accuracy":
                assert (case / "instruction.md").read_text(encoding="utf-8").strip() == "这个模型输出精度不对"


@pytest.mark.parametrize("change", ["omit", "duplicate", "mismatched", "control"])
def test_task_plan_refuses_selection_bias(change, tmp_path):
    from mindie_bench.runner.acceptance_plan import task_plan

    manifest = Path("benchmarks/engineering/acceptance.toml")
    path = tmp_path / manifest
    path.parent.mkdir(parents=True)
    text = (ROOT / manifest).read_text(encoding="utf-8")
    if change == "omit":
        text = text.replace('["incident-81", "incident-82"]', '["incident-82"]')
    elif change == "duplicate":
        text = text.replace('["incident-81", "incident-82"]', '["incident-82", "incident-82"]')
    elif change == "mismatched":
        text = text.replace('["G0", "G2"]', '["G0", "G1"]')
    else:
        text = text.replace('["service-17"]', '["service-28"]')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="partition|baseline|calibration"):
        task_plan(tmp_path)
