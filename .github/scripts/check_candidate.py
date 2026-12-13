"""Bind this checkout's declared version and release deliverables to the build.

[Role] Check the version before staging and the manifest before installation.
[Invariants] One immutable wheel and sdist, identical on every platform.
[Timeouts & Locks] Two bounded Git queries, no network operations.
[Side-Effect Policy] Only the build produces a checksum manifest and step outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def version_for_checkout(revision: str) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=10).strip()

    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("build must use a clean checkout at the triggering SHA")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    if project["name"] != "mindie-bench" or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("invalid benchmark project or release version")
    for suffix in ("", ".en"):
        notes = f"docs/releases/mindie-bench-{version}{suffix}.md"
        readme = (ROOT / f"README{suffix}.md").read_text(encoding="utf-8")
        if not (ROOT / notes).is_file() or notes not in readme:
            raise ValueError("release notes must exist and match the current version")
        badges = re.findall(r"https://img\.shields\.io/badge/[Rr]elease-v([0-9.]+)-", readme)
        if set(badges) != {version}:
            raise ValueError("release badge differs from the current version")
        for tag, wheel in re.findall(
            r"github\.com/mindie-agent/mindie-bench/releases/download/v([0-9.]+)/[\w]+-([0-9.]+)-py3-none-any\.whl",
            readme,
        ):
            if tag != version or wheel != version:
                raise ValueError("wheel download URL differs from the current version")
    return version


def check(assets: Path, expected: str | None) -> None:
    version = version_for_checkout(os.environ["GITHUB_SHA"])
    manifest = assets / "candidate-SHA256SUMS"
    names = {f"mindie_bench-{version}-py3-none-any.whl", f"mindie_bench-{version}.tar.gz"}
    files = sorted(p for p in assets.iterdir() if p != manifest and not p.name.startswith("."))
    if {p.name for p in files} != names or any(
        p.is_symlink() or not p.is_file() or not p.stat().st_size for p in files
    ):
        raise ValueError("expected exactly one candidate wheel and source distribution")
    raw = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files).encode()
    checksum = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        if manifest.read_bytes() != raw or checksum != expected:
            raise ValueError("candidate bytes differ from the build")
        return
    with manifest.open("xb") as stream:
        stream.write(raw)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8", newline="\n") as out:
        out.write(f"version={version}\nsha256={checksum}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--expected")
    check(**vars(parser.parse_args()))
