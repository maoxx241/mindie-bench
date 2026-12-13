"""Run a frozen offline diagnostic against one clean unified MindIE-Agent checkout.

[Role] Bind the measured SDK and document snapshot to the controller's judgement.
[Invariants] Fail on changed inputs, missing arms or invalid observations.
[Timeouts & Locks] Git commands and the isolated worker have independent deadlines.
[Side-Effect Policy] The child receives no user profile. Only the controller writes reports.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

from mindie_bench.host_acceptance import build_sandbox_env
from mindie_bench.io import sha256_file, tree_hash, write_json
from mindie_bench.runner.host_platform import subprocess_window_kwargs, which_native

_WORKER = Path(__file__).with_name("retrieval_worker.py")
_DISPATCH = "import runpy,sys;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"


def latency_summary(values: list[float]) -> dict:
    if any(type(value) not in (float, int) or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("nonfinite or negative duration")
    ordered = sorted(values)

    def quantile(fraction: float) -> float:
        index = (len(ordered) - 1) * fraction
        low, high = math.floor(index), math.ceil(index)
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)

    return dict(
        samples=len(values),
        mean_sec=mean(values) if values else None,
        p50_sec=quantile(0.5) if values else None,
        p95_sec=quantile(0.95) if len(values) >= 20 else None,
        p95_reason=None if len(values) >= 20 else "fewer_than_20_observations",
        quantile_method="linear_interpolation",
    )


def _revision(root: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(
            [which_native("git") or "git", "-C", str(root), *args],
            timeout=20, encoding="utf-8", **subprocess_window_kwargs(),
        ).strip()

    if not (root / "mindie_agent/knowledge/query_engine.py").is_file() or not (root / "corpora/nodes").is_dir():
        raise ValueError("a unified MindIE-Agent source checkout with corpora/nodes is required")
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root or git("status", "--porcelain"):
        raise ValueError("MindIE-Agent checkout must be clean")
    return git("rev-parse", "HEAD")


def _identity(root: Path, suite: Path) -> dict[str, str]:
    return {
        "agent_sha": _revision(root),
        "package_sha256": tree_hash(root / "mindie_agent"),
        "corpus_sha256": tree_hash(root / "corpora"),
        "query_engine_sha256": sha256_file(root / "mindie_agent/knowledge/query_engine.py"),
        "worker_sha256": sha256_file(_WORKER),
        "labels_sha256": sha256_file(suite / "unified-targets.json"),
        "prompts_sha256": sha256_file(suite / "unified-prompts.json"),
    }


def _validate(report: dict, manifest: dict, identity: dict[str, str]) -> None:
    if report["snapshot"] != manifest["snapshot"] or report["query_engine_sha256"] != identity["query_engine_sha256"]:
        raise ValueError("agent or corpus drift")
    expected = {row["instance_id"]: row for row in manifest["tasks"]}
    missing = {key for key, row in expected.items() if row["scope"] == "unlabelled"}
    if len(expected) != 25 or len(missing) != 11 or sorted(missing) != sorted(report["unlabelled"]):
        raise ValueError("incomplete retrieval denominator")
    variants = {"original", "dev_context", "dev_tokens", "check_model_len", "check_context"}
    if set(report["records"]) != variants or set(report["metrics"]) != variants:
        raise ValueError("missing query variant")
    for variant, rows in report["records"].items():
        if len(rows) != 14 or {r["instance_id"] for r in rows} != expected.keys() - missing:
            raise ValueError("missing or duplicated query")
        for row in rows:
            label = expected[row["instance_id"]]
            if (row["scope"], row["target"]) != (label["scope"], label["target"]):
                raise ValueError("observation is not bound to its target")
            if variant == "original" and row["query_sha256"] != label["prompt_sha256"]:
                raise ValueError("query digest mismatch")
            if len(row["explain_sec"]) != len(row["top5"]):
                raise ValueError("missing explanation timing")
    if len(report["applicability"]) != 9 or len(report["codes"]) != 10:
        raise ValueError("missing applicability or error-code controls")


def evaluate_retrieval(agent_root: Path, suite: Path, output: Path) -> dict:
    root, suite, output = agent_root.resolve(strict=True), suite.resolve(strict=True), output.resolve()
    if output.exists() or output.is_relative_to(root) or output.is_relative_to(suite):
        raise ValueError("choose a fresh output directory outside the agent and the suite")
    identity = _identity(root, suite)
    manifest = json.loads((suite / "unified-targets.json").read_bytes())
    prompts = json.loads((suite / "unified-prompts.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="mindie-retrieval-") as directory:
        home = Path(directory).resolve()
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "-c", _DISPATCH, str(root), str(_WORKER)],
            env=build_sandbox_env(home),
            cwd=home,
            input=json.dumps(dict(manifest=manifest, prompts=prompts), allow_nan=False),
            encoding="utf-8", capture_output=True, timeout=300, **subprocess_window_kwargs(),
        )
    if result.returncode:
        raise ValueError(f"retrieval probe failed ({result.returncode}): {result.stderr[-900:]}")
    if _identity(root, suite) != identity:
        raise ValueError("retrieval inputs changed during the run")
    report = json.loads(result.stdout)
    _validate(report, manifest, identity)
    observations = [row for rows in report["records"].values() for row in rows]
    report.update(
        schema="mindie-bench-unified-retrieval/1", **identity,
        query_latency=latency_summary([row["query_sec"] for row in observations]),
        explain_latency=latency_summary([sec for row in observations for sec in row["explain_sec"]]),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", report, exclusive=True)
    return report
