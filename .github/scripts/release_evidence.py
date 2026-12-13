"""Assemble and verify a single mindie-bench release from measured evidence.

[Role] Bind the exact package bytes, installed-wheel trials and benchmark to one revision.
[Invariants] Every public object is allowlisted and checked against its downloaded digest.
[Timeouts & Locks] Local inputs only. The caller bounds remote reads.
[Side-Effect Policy] Staging writes only inside the designated release directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tomllib
from pathlib import Path

from mindie_bench.release import _markdown
from mindie_bench.release_contract import BenchmarkReport, ReleaseSuite

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "mindie-agent/mindie-bench"
PLATFORMS = ("linux", "darwin", "win32")
REPORTS = {"benchmark-results.json", "benchmark-results.md"}


def packages(version: str) -> set[str]:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("expected a numeric three-part release version")
    return {f"mindie_bench-{version}-py3-none-any.whl", f"mindie_bench-{version}.tar.gz"}


def public_asset_names(version: str) -> set[str]:
    return (
        packages(version)
        | REPORTS
        | {
            "benchmark-SHA256SUMS",
            "usability-acceptance.json",
            "release-notes.md",
            "SHA256SUMS",
        }
    )


def parse_sums(raw: bytes) -> dict[str, str]:
    result = {}
    for line in raw.decode("utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64}) [ *]([A-Za-z0-9_][A-Za-z0-9_.-]*)", line)
        if not match or match[2] in result:
            raise ValueError("invalid or repeated release checksum")
        result[match[2]] = match[1]
    if not result:
        raise ValueError("empty release checksums")
    return result


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_benchmark(raw: bytes, markdown: bytes, version: str, revision: str) -> None:
    suite_bytes = (ROOT / "benchmarks/release.json").read_bytes()
    suite = ReleaseSuite.model_validate_json(suite_bytes, strict=True)
    report = BenchmarkReport.model_validate_json(raw, strict=True)
    if (
        not report.release_gate
        or report.repository != REPOSITORY
        or report.version != version
        or report.tool.version != version
        or report.suite != suite.suite
        or report.suite_sha256 != sha256(suite_bytes)
        or any(
            identity is None or identity.revision != revision or identity.dirty
            for identity in (
                report.source,
                report.source_after,
                report.tool.source,
                report.tool.source_after,
            )
        )
    ):
        raise ValueError("benchmark source, runner or suite differs from the clean candidate")
    declared = [(c.id, c.kind, c.required, c.repetitions) for c in suite.cases]
    observed = [(c.id, c.kind, c.required, c.repetitions_planned) for c in report.cases]
    if observed != declared:
        raise ValueError("benchmark case coverage differs from the selected suite")
    if markdown.decode("utf-8").replace("\r\n", "\n") != _markdown(report.model_dump()):
        raise ValueError("benchmark summary differs from the measured report")


def _validate_smoke(cells: dict, version: str, revision: str, artifacts: dict[str, str]) -> None:
    if set(cells) != set(PLATFORMS):
        raise ValueError("expected installed-wheel evidence on all three platforms")
    for platform in PLATFORMS:
        cell = cells[platform]
        expected = {
            "schema": "mindie-bench-wheel-smoke/1",
            "platform": platform,
            "repository": REPOSITORY,
            "version": version,
            "revision": revision,
            "asset_sha256": artifacts,
            "demo": ["completed_pass"] * 3,
            "installed_modules_verified": True,
            "status": "passed",
        }
        if cell != expected or cell["installed_modules_verified"] is not True:
            raise ValueError(f"installed-wheel evidence differs for {platform}")


def validate_evidence(repository: str, version: str, revision: str, assets, read) -> dict[str, str]:
    if repository != REPOSITORY or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("expected an exact mindie-bench source revision")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if project["name"] != "mindie-bench" or project["version"] != version:
        raise ValueError("release version differs from the checked-out project")
    required = public_asset_names(version)
    names = {row["name"] for row in assets}
    if len(names) != len(assets) or names != required or any(row["size"] <= 0 for row in assets):
        raise ValueError("release artifacts are incomplete, repeated or unexpected")
    sums = parse_sums(read("SHA256SUMS"))
    if set(sums) != names - {"SHA256SUMS"}:
        raise ValueError("release checksums do not cover the complete asset set")
    # Package bodies are streamed separately by the publisher and public verifier.
    for name in set(sums) - packages(version):
        if sha256(read(name)) != sums[name]:
            raise ValueError(f"release evidence digest mismatch: {name}")
    if parse_sums(read("benchmark-SHA256SUMS")) != {name: sums[name] for name in REPORTS}:
        raise ValueError("benchmark checksums differ from the measured assets")
    if read("release-notes.md") != (ROOT / f"docs/releases/mindie-bench-{version}.md").read_bytes():
        raise ValueError("release notes differ from the checked-out version")
    _validate_benchmark(read("benchmark-results.json"), read("benchmark-results.md"), version, revision)
    _validate_smoke(
        json.loads(read("usability-acceptance.json")),
        version,
        revision,
        {name: sums[name] for name in packages(version)},
    )
    return sums


def validate_directory(directory: Path, version: str, revision: str) -> dict[str, str]:
    files = list(directory.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in files):
        raise ValueError("expected only regular files in the release directory")
    sums = validate_evidence(
        REPOSITORY,
        version,
        revision,
        [{"name": p.name, "size": p.stat().st_size} for p in files],
        lambda name: (directory / name).read_bytes(),
    )
    for name in packages(version):
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sums[name]:
                raise ValueError(f"package digest mismatch: {name}")
    return sums


def assemble(assets: Path, smoke: Path, version: str, revision: str, candidate_sha256: str) -> None:
    manifest = assets / "candidate-SHA256SUMS"
    raw = manifest.read_bytes()
    if sha256(raw) != candidate_sha256 or set(parse_sums(raw)) != packages(version):
        raise ValueError("downloaded package manifest differs from the build")
    if {p.name for p in smoke.iterdir()} != {f"{name}.json" for name in PLATFORMS}:
        raise ValueError("expected one smoke report for each supported platform")
    cells = {p.stem: json.loads(p.read_bytes()) for p in smoke.iterdir()}
    _validate_smoke(cells, version, revision, parse_sums(raw))
    (assets / "usability-acceptance.json").write_text(
        json.dumps(cells, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (assets / "release-notes.md").write_bytes(
        (ROOT / f"docs/releases/mindie-bench-{version}.md").read_bytes()
    )
    manifest.unlink()
    checksums = "".join(f"{sha256(p.read_bytes())}  {p.name}\n" for p in sorted(assets.iterdir()))
    (assets / "SHA256SUMS").write_bytes(checksums.encode())
    validate_directory(assets, version, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--candidate-sha256", required=True)
    assemble(**vars(parser.parse_args()))
