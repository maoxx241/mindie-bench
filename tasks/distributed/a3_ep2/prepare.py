"""Materialize an isolated, reproducible source-only repository and a separate sealed task."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare(output: Path) -> str:
    output.mkdir(parents=True, exist_ok=False)
    repo = output / "source"
    repo.mkdir()
    normalized = (HERE / "source/route.py").read_text(encoding="utf-8").encode("utf-8")
    (repo / "route.py").write_bytes(normalized)
    env = {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "MindIE Bench"
        env[f"GIT_{role}_EMAIL"] = "bench@example.invalid"
        env[f"GIT_{role}_DATE"] = "2026-01-01T00:00:00+0000"

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, env=env, text=True).strip()

    git("init", "-q", "--initial-branch=main", "--object-format=sha1")
    git("add", "--chmod=-x", "route.py")
    git("commit", "-q", "-m", "Provide the EP2 route planner")
    commit = git("rev-parse", "HEAD")
    task = output / "task"
    task.mkdir()
    for name in ("instruction.md", "challenge.toml", "oracle", "verifier"):
        target = task / ("task.toml" if name == "challenge.toml" else name)
        src = HERE / name
        if src.is_file():
            shutil.copyfile(src, target)
        else:
            shutil.copytree(src, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    import tomllib

    spec = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    if spec["environment"]["l3"]["base_commit"] != commit:
        raise ValueError(f"Unexpected synthetic base commit {commit}")
    return commit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new private directory")
    print(prepare(parser.parse_args().output))
