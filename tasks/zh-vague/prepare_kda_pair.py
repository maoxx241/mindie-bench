"""Materialize the two KDA L2 baselines in the checkout's ignored repositories/.

Use before soundness or matrix admission. Only the named task's baseline file
enters its one-commit Git repository. Neither repository has an upstream,
a parent commit, a sibling implementation or a reference patch.
"""

import hashlib
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = "vllm_ascend/ops/triton/kda/kda.py"


def prepare(root: Path) -> Path:
    spec = tomllib.loads((root / "task.toml").read_text(encoding="utf-8"))
    source = (root / "baseline/kda.py").read_text(encoding="utf-8").encode()
    if hashlib.sha256(source).hexdigest() != spec["task"]["source"]["baseline_sha256"]:
        raise ValueError("KDA source content mismatch")
    revision = spec["environment"]["l2"]["base_commit"]
    role = spec["task"]["role"]
    repo = root.parents[2] / "repositories" / f"kda-{role}-{revision[:12]}"
    if (root / spec["environment"]["l2"]["repo_path"]).resolve() != repo or repo.is_symlink():
        raise ValueError("KDA source location mismatch")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    for who in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{who}_NAME"] = "MindIE Bench"
        env[f"GIT_{who}_EMAIL"] = "bench@example.invalid"
        env[f"GIT_{who}_DATE"] = "2026-01-01T00:00:00+0000"

    def git(directory: Path, *args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=directory, env=env, text=True, timeout=20
        ).strip()

    def verify(directory: Path) -> None:
        if not (directory / ".git").is_dir() or git(directory, "rev-parse", "HEAD") != revision:
            raise ValueError("KDA baseline commit mismatch")
        if git(directory, "status", "--porcelain") or git(directory, "rev-list", "--all") != revision:
            raise ValueError("KDA repository has unexpected edits or history")
        if git(directory, "ls-files") != TARGET or (directory / TARGET).read_bytes() != source:
            raise ValueError("KDA worktree content mismatch")

    if repo.exists():
        verify(repo)
        return repo
    repo.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=repo.parent) as folder:
        tree = Path(folder) / "source"
        file = tree / TARGET
        file.parent.mkdir(parents=True)
        file.write_bytes(source)
        git(tree, "init", "-q", "--object-format=sha1", "--initial-branch=main")
        git(tree, "add", "--chmod=-x", TARGET)
        git(tree, "commit", "-q", "-m", "Packed KDA tensor backend")
        verify(tree)
        tree.rename(repo)
    return repo


if __name__ == "__main__":
    for task_role in ("seed", "eval"):
        print(prepare(HERE / f"vllm-ascend-kda-varlen-chunk-{task_role}-zh"))
