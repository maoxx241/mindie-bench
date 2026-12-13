"""Exercise local recipe assembly without embedding product files or reference fixes."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.evaluation.task_audit import audit_tasks
from mindie_bench.models import TaskSpec

RECIPE = Path(__file__).resolve().parents[1] / "benchmarks/diagnostic_repairs"


def test_local_exercises_are_commit_bound_and_excluded_from_primary_counts(tmp_path):
    recipe = runpy.run_path(str(RECIPE / "materialize.py"))
    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        command = [
            "git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
            "-c", "core.autocrlf=false", *args,
        ]
        return subprocess.run(
            command, cwd=source, check=True, capture_output=True, text=True, timeout=15,
        ).stdout.strip()

    git("init", "-q")
    files = [source / name for group in recipe["FILES"].values() for name in group]
    for content in ("first", "second"):
        for item in files:
            item.parent.mkdir(exist_ok=True, parents=True)
            item.write_text(f"example = '{content}'\n", encoding="utf-8")
        (source / "unrelated.txt").write_text("not for the exercise " + content)
        git("add", ".")
        git("commit", "-qm", content)
    files[0].write_text("pending local edit")
    base, fixed = git("rev-parse", "HEAD~"), git("rev-parse", "HEAD")
    output = tmp_path / "local"
    materialize = recipe["materialize"]
    with pytest.raises(ValueError, match="reference changes"):
        materialize(source, base, base, output)
    assert not output.exists()
    with pytest.raises(ValueError, match="outside"):
        materialize(source, base, fixed, source / "wrong")
    roots = materialize(source, "HEAD~", "HEAD", output)
    assert files[0].read_text() == "pending local edit"
    assert (output / ".gitignore").read_text().strip() == "*"
    with pytest.raises(FileExistsError):
        materialize(source, base, fixed, output)
    specs = [TaskSpec.load(root) for root in roots]
    audit = audit_tasks(roots, specs, "l2", None)
    assert audit["total"] == 2 and audit["eligible_eval"] == 0
    assert audit["blockers"] == {"not_verified": 2}
    for root, spec in zip(roots, specs, strict=True):
        assert spec.environment["l2"].base_commit == base
        assert spec.task.source["fix_commit"] == fixed
        patch = (root / "oracle/gold_patch.diff").read_text()
        assert "unrelated" not in patch and "pending" not in patch
        assert all(target in patch for target in spec.mindie_knowledge.target_files)
        protected = dict(freeze_oracle(root, spec.oracle).files)
        assert {"oracle/gold_patch.diff", "verifier/judge.py", "verifier/scenario.py"} <= protected.keys()
        prompt = (root / "instruction.md").read_text(encoding="utf-8")
        assert not any(target in prompt for target in spec.mindie_knowledge.target_files)
        # A missing runtime is never a qualifying baseline failure.
        execution = subprocess.run(
            [sys.executable, "-I", "-B", str(root / "verifier/judge.py")],
            env=dict(os.environ, MINDIE_BENCH_WORKSPACE=str(source)), cwd=source, timeout=15, capture_output=True,
        )
        assert execution.returncode != 0
        assert json.loads(execution.stdout)["verification_status"] == "unsupported"
    controls = runpy.run_path(str(RECIPE / "controls.py"))
    (roots[0] / "oracle/gold_patch.diff").write_text("wrong")
    with pytest.raises(ValueError, match="Reference differs"):
        controls["run"](roots[0], tmp_path / "results", None)
    assert not (tmp_path / "results/reference").exists()
