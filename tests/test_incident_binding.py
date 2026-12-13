import hashlib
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
        p.symlink_to(work / "traffic.json")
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
