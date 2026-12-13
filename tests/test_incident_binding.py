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
