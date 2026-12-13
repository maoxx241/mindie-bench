"""Prepare one full source snapshot for a symptom-only native client.

[Role] Stage public observations and a pinned source tree without Git history.
[Invariants] Only the controller can see the index. The submitted patch excludes
unaltered observation data and host settings. Hidden verification runs elsewhere.
[Timeouts & Locks] Every Git call has a 45 second deadline, with a private index.
[Side-Effect Policy] Write only a new workspace, private index and final patch.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from mindie_bench.io import is_ignored_cache_path, sha256_file
from mindie_bench.models import TaskSpec
from mindie_bench.runner.field import ACCESS, read_regular
from mindie_bench.runner.host_platform import subprocess_window_kwargs, which_native
from mindie_bench.runner.source_projection import diff_paths, project_source

OBSERVATIONS = "observations.json"


def prompt(root: Path, work: Path | str, spec: TaskSpec) -> str:
    """Keep the access terms outside the literal user instruction."""
    text = read_regular(root / "instruction.md", 1024).decode().strip()
    if len(text.splitlines()) != 1 or not spec.edit_scope or spec.edit_scope.files:
        raise ValueError("expected a single symptom and a directory-level scope")
    directories = "、".join(spec.edit_scope.prefixes)
    scope = f"完整源码快照无 Git 历史。只允许修改 {directories} 下的实现，保留现有服务能力。请在最终答复中说明定位依据及验证范围。"
    access = ACCESS.format(work=work, seconds=f"{spec.budget.timeout_sec:g}")
    return access.replace("</environment>", scope + "\n</environment>") + text


class RepositoryIncident:
    def __init__(self, root: Path, repo: Path, work: Path, private: Path, spec: TaskSpec):
        self.revision = spec.environment["l2"].base_commit
        self.work = work.resolve()
        self.private = private.resolve()
        self.repo = repo.resolve(strict=True)
        for tree in (self.private, root.resolve(strict=True), self.repo):
            if tree.is_relative_to(self.work) or self.work.is_relative_to(tree):
                raise ValueError("workspace intersects protected source")
        self.git = which_native("git") or "git"
        self.git_dir = subprocess.run(
            [self.git, "-C", str(self.repo), "rev-parse", "--absolute-git-dir"],
            capture_output=True, text=True, timeout=15, check=True, **subprocess_window_kwargs(),
        ).stdout.strip()
        self.index = self.private / "index"
        self.observations = self.work / OBSERVATIONS
        self.public = root / "environment" / OBSERVATIONS
        if self.public.resolve(strict=True) != root.resolve() / "environment" / OBSERVATIONS:
            raise ValueError("indirect public observations")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_INDEX_FILE=str(self.index), GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        self.index_sha = ""
        self.public_sha = ""

    def _git(self, *args: str) -> bytes:
        return subprocess.run(
            [self.git, "--git-dir=" + self.git_dir, "-c", "core.autocrlf=false", "-c", "core.fsmonitor=false",
             "-c", "core.hooksPath=" + os.devnull, "--work-tree=" + str(self.work), *args],
            cwd=self.work, env=self.env, check=True, capture_output=True, timeout=45, **subprocess_window_kwargs(),
        ).stdout

    def prepare(self) -> Path:
        self.work.mkdir(mode=0o700, exist_ok=False)
        self.private.mkdir(mode=0o700, exist_ok=False)
        if self._git("rev-parse", self.revision + "^{commit}").decode().strip() != self.revision:
            raise ValueError("expected the pinned source commit")
        self._git("read-tree", self.revision)
        self._git("checkout-index", "-a")
        project_source(self.work)
        for path in self.work.rglob("*"):
            if path.is_symlink() and not path.resolve().is_relative_to(self.work):
                raise ValueError("source link leaves the snapshot")
        for name in (".git", "oracle", "verifier", OBSERVATIONS):
            if (self.work / name).exists() or (self.work / name).is_symlink():
                raise ValueError("reserved workspace path")
        with self.observations.open("xb") as stream:
            stream.write(read_regular(self.public, 1 << 20))
        self.observations.chmod(0o400)
        self.public_sha = sha256_file(self.public)
        self.index_sha = sha256_file(self.index)
        return self.work

    def submit(self, dest: Path) -> list[str]:
        if (self.work.is_symlink() or (self.work / ".git").exists() or (self.work / ".git").is_symlink()
                or not self.index_sha or sha256_file(self.index) != self.index_sha):
            raise ValueError("source snapshot or index changed")
        if sha256_file(self.public) != self.public_sha or read_regular(self.observations, 1 << 20) != self.public.read_bytes():
            raise ValueError("modified incident observations")
        paths = [*diff_paths(), ":(exclude)" + OBSERVATIONS]
        extra = self._git("ls-files", "--others", "--exclude-standard", "-z", *paths).split(b"\0")
        names = [os.fsdecode(x) for x in extra if x and not is_ignored_cache_path(Path(os.fsdecode(x)))]
        if len(names) > 1024:
            raise ValueError("too many added files")
        if names:
            self._git("--literal-pathspecs", "add", "--intent-to-add", "--", *names)
        args = ["diff", "--no-ext-diff", "--no-textconv", "--no-renames"]
        changed = self._git(*args, "--name-only", "-z", self.revision, *paths).split(b"\0")
        patch = self._git(*args, "--binary", self.revision, *paths)
        if len(patch) > 8 * 1024 * 1024:
            raise ValueError("patch exceeds verifier limit")
        with dest.open("xb") as stream:
            stream.write(patch)
        return sorted(os.fsdecode(p) for p in changed if p)
