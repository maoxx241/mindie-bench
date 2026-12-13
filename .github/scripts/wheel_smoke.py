"""Exercise the installed candidate outside the checkout on each supported OS.

[Role] Check the actual package module inventory, entry point and three demo receipts.
[Invariants] Only the measured candidate may contribute to publication.
[Timeouts & Locks] Every child has a finite deadline. No retry or lock.
[Side-Effect Policy] Isolated temporary home and workspace. Only a bounded summary escapes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import mindie_bench


def smoke(assets: Path, version: str, revision: str, output: Path) -> None:
    wheel = assets / f"mindie_bench-{version}-py3-none-any.whl"
    sdist = assets / f"mindie_bench-{version}.tar.gz"
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (wheel, sdist)}
    root = Path(mindie_bench.__file__).resolve().parent
    if (
        not sys.flags.isolated
        or sys.prefix == sys.base_prefix
        or root.parent.name != "site-packages"
        or not root.is_relative_to(Path(sys.prefix).resolve())
        or importlib.metadata.version("mindie-bench") != version
    ):
        raise ValueError("smoke requires the installed candidate in an isolated venv")
    with zipfile.ZipFile(wheel) as archive:
        modules = {
            name
            for name in archive.namelist()
            if name.startswith("mindie_bench/") and name.endswith(".py")
        }
        actual = {p.relative_to(root.parent).as_posix() for p in root.rglob("*.py")}
        if (
            not modules
            or modules != actual
            or any(archive.read(name) != (root.parent / name).read_bytes() for name in modules)
        ):
            raise ValueError("installed modules differ from the measured wheel")
    executable = Path(sys.executable).with_name(
        "mindie-bench.exe" if os.name == "nt" else "mindie-bench"
    )
    with tempfile.TemporaryDirectory(prefix="bench-wheel-") as directory:
        home = Path(directory)
        env = dict(os.environ, HOME=directory, USERPROFILE=directory)
        env.pop("PYTHONPATH", None)
        for args in (["--help"], ["host-accept", "--help"], ["demo", "--output", str(home / "demo")]):
            subprocess.run(
                [str(executable), *args],
                check=True,
                cwd=home,
                env=env,
                timeout=180,
                stdout=subprocess.DEVNULL,
            )
        receipts = [json.loads(p.read_bytes()) for p in (home / "demo/run").glob("*/trial_receipt.json")]
        states = [row["terminal_status"] for row in receipts]
        if states != ["completed_pass"] * 3 or any(row["errors"] for row in receipts):
            raise ValueError("installed wheel failed its synthetic trials")
    report = dict(
        schema="mindie-bench-wheel-smoke/1",
        platform=sys.platform,
        repository="mindie-agent/mindie-bench",
        version=version,
        revision=revision,
        asset_sha256=files,
        demo=states,
        installed_modules_verified=True,
        status="passed",
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{sys.platform}.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    smoke(**vars(parser.parse_args()))
