"""Build a fixed one-commit scheduler repository, apart from all verifier inputs."""

import argparse
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare(root: Path) -> str:
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    repo = root / "source"
    repo.mkdir()
    source = (HERE / "source/window.py").read_text(encoding="utf-8").encode()
    (repo / "window.py").write_bytes(source)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "MindIE Bench"
        env[f"GIT_{role}_EMAIL"] = "bench@example.invalid"
        env[f"GIT_{role}_DATE"] = "2026-01-01T00:00:00+0000"

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, env=env, text=True).strip()

    git("init", "-q", "--object-format=sha1", "--initial-branch=main")
    git("add", "--chmod=-x", "window.py")
    git("commit", "-q", "-m", "Provide the packed recurrent scheduler")
    commit = git("rev-parse", "HEAD")
    task = root / "task"
    task.mkdir()
    shutil.copyfile(HERE / "challenge.toml", task / "task.toml")
    shutil.copyfile(HERE / "instruction.md", task / "instruction.md")
    for name in ("verifier", "oracle"):
        shutil.copytree(HERE / name, task / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    spec = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    if commit != spec["environment"]["l3"]["base_commit"]:
        raise ValueError(f"Unexpected scheduler commit {commit}")
    return commit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(prepare(parser.parse_args().directory))
