"""Create local-only L2 exercises from two operator-selected Git revisions.

Only the operator's new output directory receives reference diffs and local paths.
The controller's existing WorktreeSlot handles the source checkout and cleanup.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {
    "experiment": (
        "mindie_agent/exp/api.py",
        "mindie_agent/exp/evaluator.py",
        "mindie_agent/exp/ledger.py",
        "mindie_agent/cli/workflows.py",
    ),
    "checkpoint": ("mindie_agent/check/checkpoint.py", "mindie_agent/core/io.py"),
}


def materialize(source: Path, base: str, fixed: str, output: Path) -> list[Path]:
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(source) or output.is_relative_to(HERE.parents[1] / "tasks"):
        raise ValueError("Keep private exercises outside the source checkout and the active task bank")

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(source), *args], check=True, capture_output=True, timeout=30,
        ).stdout

    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != source:
        raise ValueError("Expected a Git checkout root")
    start, end = [
        git("rev-parse", "--verify", "--end-of-options", rev + "^{commit}").decode().strip()
        for rev in (base, fixed)
    ]
    patches = {}
    for name, files in FILES.items():
        patch = git("diff", "--no-ext-diff", "--no-textconv", "--no-color", start, end, "--", *files)
        if not patch:
            raise ValueError(f"Selected revisions contain no {name} reference changes")
        patches[name] = patch

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    roots = []
    for name, patch in patches.items():
        root = output / f"diagnostic-{name}"
        roots.append(root)
        (root / "oracle").mkdir(parents=True)
        (root / "oracle/gold_patch.diff").write_bytes(patch)
        shutil.copyfile(HERE / (name + ".md"), root / "instruction.md")
        verifier = root / "verifier"
        verifier.mkdir()
        shutil.copyfile(HERE / "judge.py", verifier / "judge.py")
        shutil.copyfile(HERE / (name + ".py"), verifier / "scenario.py")
        if name == "experiment":
            shutil.copyfile(HERE.parent / "exp_gate.py", verifier / "exp_gate.py")
        (verifier / "test.sh").write_text(
            '#!/bin/bash\nset -eu\nexec "${MINDIE_BENCH_PYTHON:?select the product Python environment}" -I -B '
            '"$MINDIE_BENCH_ORACLE_ROOT/verifier/judge.py"\n', encoding="utf-8", newline="\n",
        )
        (root / "task.toml").write_text(
            f'''schema_version = "1.0"
[task]
instance_id = "{root.name}"
domain_category = "agent_protocol"
difficulty = "hard"
evidence = "candidate"
[task.source]
fix_commit = "{end}"
validation_scope = "Offline product regression with generated inputs. No serving or NPU claim."
[mindie_knowledge]
knowledge_gradient = "no_hit"
target_files = {json.dumps(FILES[name])}
[budget]
max_turns = 80
max_npu_runs = 1
timeout_sec = 1800
verifier_timeout_sec = 120
[environment.l2]
repo_path = {json.dumps(str(source))}
base_commit = "{start}"
''', encoding="utf-8", newline="\n",
        )
    return roots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--output", type=Path, required=True)
    for task in materialize(**vars(parser.parse_args())):
        print(task.name)
