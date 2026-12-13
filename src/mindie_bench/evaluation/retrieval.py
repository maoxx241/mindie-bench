"""Run a frozen offline diagnostic against one clean unified MindIE-Agent checkout.

[Role] Bind the measured SDK and document snapshot to the controller's judgement.
[Invariants] Fail on changed inputs, missing arms or invalid observations.
[Timeouts & Locks] Git commands and the isolated worker have independent deadlines.
[Side-Effect Policy] The child receives no user profile. Only the controller writes reports.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from pathlib import Path
from statistics import mean

from mindie_bench.host_acceptance import build_sandbox_env
from mindie_bench.io import digest, sha256_file, tree_hash, write_json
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


def _unique(pairs: list[tuple]) -> dict:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON key")
    return out


def _public(suite: Path) -> dict:
    """Read only instruction text and public observations for the scored engineering tasks."""
    repo = suite.parents[1]
    engineering = repo / "benchmarks/engineering"
    bank = tomllib.loads((engineering / "acceptance.toml").read_text(encoding="utf-8"))
    sources = {}
    for group, base, subdir, files in (
        ("repository", repo / "tasks/zh-vague", "", ("environment/observations.json",)),
        ("replay", engineering / "field", "public", ("service.py", "traffic.json")),
        ("hardware", repo / "tasks/inference", "", ("environment.md",)),
    ):
        for category in ("functional", "performance", "accuracy"):
            for key in bank[group].get(category, []):
                if key in sources or not re.fullmatch("[a-z0-9_-]+", key):
                    raise ValueError("invalid or duplicate engineering task")
                folder = base / key / subdir
                sources[key] = {
                    "prompt": (folder / "instruction.md").read_text(encoding="utf-8").strip(),
                    "public_sha256": {name: sha256_file(folder / name) for name in files},
                }
    return sources


def _identity(root: Path, suite: Path, public: dict) -> dict[str, str]:
    return {
        "agent_sha": _revision(root),
        "package_sha256": tree_hash(root / "mindie_agent"),
        "corpus_sha256": tree_hash(root / "corpora"),
        "query_engine_sha256": sha256_file(root / "mindie_agent/knowledge/query_engine.py"),
        "controller_sha256": sha256_file(Path(__file__)),
        "worker_sha256": sha256_file(_WORKER),
        "labels_sha256": sha256_file(suite / "unified-targets.json"),
        "prompts_sha256": sha256_file(suite / "unified-prompts.json"),
        "public_sha256": digest(public),
    }


def _plan(manifest: dict, prompts: dict, public: dict) -> dict[str, list[dict]]:
    tasks = {task["instance_id"]: task for task in manifest["tasks"]}
    if not tasks or tasks.keys() != prompts.keys() or tasks.keys() != public.keys():
        raise ValueError("missing or extra engineering task")
    if len(tasks) != len(manifest["tasks"]):
        raise ValueError("duplicate engineering task")
    originals: dict[str, list[str]] = {}
    observed = []

    def entry(text: str, keys: list[str]) -> dict:
        task = tasks[keys[0]]
        unique = len(keys) == 1
        return dict(
            query=text,
            query_sha256=hashlib.sha256(text.encode()).hexdigest(),
            instance_ids=keys,
            scope=task["scope"] if unique else "ambiguous",
            targets=[t["unit_id"] for t in task["targets"]] if unique else [],
        )

    for key, task in tasks.items():
        prompt = prompts[key]
        if (
            not prompt
            or prompt != public[key]["prompt"]
            or hashlib.sha256(prompt.encode()).hexdigest() != task["prompt_sha256"]
            or public[key]["public_sha256"] != task["public_sha256"]
        ):
            raise ValueError(f"public source or prompt drift: {key}")
        originals.setdefault(prompt, []).append(key)
        row = entry(prompt + "\n" + task["observations"], [key])
        if not task["observations"].strip() or row["query_sha256"] != task["observed_sha256"]:
            raise ValueError(f"observed query drift: {key}")
        if (
            not task["reason"].strip()
            or row["scope"] not in ("direct", "adjacent", "unlabelled")
            or bool(row["targets"]) != (row["scope"] != "unlabelled")
            or len(row["targets"]) != len(set(row["targets"]))
        ):
            raise ValueError(f"invalid evidence label: {key}")
        observed.append(row)
    raw = [entry(text, keys) for text, keys in originals.items()]
    if len({r["query_sha256"] for r in raw + observed}) != len(raw) + len(observed):
        raise ValueError("duplicate observed query")
    return {"original": raw, "with_observations": observed}


def _verify_evidence(root: Path, manifest: dict, identity: dict) -> set[str]:
    if (
        manifest["corpus_sha256"] != identity["corpus_sha256"]
        or not re.fullmatch("[0-9a-f]{40}", manifest["corpus_revision"])
        or not re.fullmatch("sha256:[0-9a-f]{64}", manifest["snapshot"])
    ):
        raise ValueError("corpus drift: review and label the new snapshot before measuring")
    paths = list((root / "corpora/nodes").rglob("unit-*.md"))
    docs = {p.stem: p for p in paths}
    if len(docs) != len(paths) or len(docs) != manifest["documents"]:
        raise ValueError("incomplete corpus inventory")
    targets = set()
    for task in manifest["tasks"]:
        for target in task["targets"]:
            uid = target["unit_id"]
            if uid not in docs or sha256_file(docs[uid]) != target["source_sha256"]:
                raise ValueError(f"target document drift: {uid}")
            body = docs[uid].read_text(encoding="utf-8").partition("\n---\n")[2]
            if not target["evidence"].strip() or target["evidence"] not in body:
                raise ValueError(f"unsupported passage: {uid}")
            targets.add(uid)
    checked = set()
    for check in manifest["applicability"]:
        uid, ctx, conflict = check["unit_id"], check["conditions"], check["conflict"]
        if (
            uid in checked
            or uid not in targets
            or len(conflict) != 1
            or not conflict.keys() <= ctx.keys()
            or ctx | conflict == ctx
        ):
            raise ValueError(f"invalid applicability control: {uid}")
        checked.add(uid)
    if not checked:
        raise ValueError("missing applicability controls")
    return set(docs)


def _rank(targets: list[str], top: list[str]) -> int | None:
    return next((i for i, uid in enumerate(top, 1) if uid in targets), None)


def _aggregate(rows: list[dict], key: str) -> dict:
    hits = [r[key] for r in rows if r[key] is not None]
    return {
        "n": len(rows),
        "hit1": hits.count(1),
        "hit3": sum(r <= 3 for r in hits),
        "hit5": len(hits),
        "mrr5": round(sum(1 / r for r in hits) / len(rows), 4) if rows else None,
    }


def _metrics(rows: list[dict]) -> dict:
    explanations = [item for row in rows for item in row["explanations"]]
    counts = {
        "queries": len(rows),
        "ambiguous": sum(r["scope"] == "ambiguous" for r in rows),
        "unlabelled": sum(r["scope"] == "unlabelled" for r in rows),
        "query_estimated_tokens": sum(r["query_estimated_tokens"] for r in rows),
        "explain_estimated_tokens": sum(u["estimated_tokens"] for u in explanations),
        "body_delivery": dict(
            attempts=len(explanations),
            exact=sum(u["delivered"] for u in explanations),
            budget_excluded=sum(u["budget_excluded"] for u in explanations),
        ),
    }
    for scope in ("direct", "adjacent"):
        selected = [r for r in rows if r["scope"] == scope]
        counts[scope] = dict(
            knowledge=_aggregate(selected, "rank"),
            naive=_aggregate(selected, "naive_rank"),
            explained=sum(r["explained"] for r in selected),
            ready=sum(r["ready"] for r in selected),
        )
    return counts


def _paired(original: list[dict], with_observations: list[dict]) -> dict:
    """Compare top-five recovery only where both queries share one known case."""
    after = {r["instance_ids"][0]: r["rank"] is not None for r in with_observations}
    result = {}
    for scope in ("direct", "adjacent"):
        pairs = Counter(
            (r["rank"] is not None, after[r["instance_ids"][0]])
            for r in original if r["scope"] == scope
        )
        result[scope] = dict(
            n=pairs.total(), both=pairs[True, True], neither=pairs[False, False],
            gained=pairs[False, True], lost=pairs[True, False],
        )
    return result


def _score(row: dict, planned: dict, docs: set[str]) -> dict:
    if row["query_sha256"] != planned["query_sha256"]:
        raise ValueError("unexpected or duplicated query")
    for candidates in (row["top5"], row["naive_top5"]):
        if len(candidates) > 5 or len(set(candidates)) != len(candidates) or not set(candidates) <= docs:
            raise ValueError("invalid candidate ranking")
    explanations = row["explanations"]
    if row["top5"] != [item["unit_id"] for item in explanations]:
        raise ValueError("missing or mismatched explanation")
    tokens = [row["query_estimated_tokens"]]
    for item in explanations:
        tokens.extend((item["estimated_tokens"], item["minimum_tokens"]))
        if any(type(item[k]) is not bool for k in ("delivered", "ready", "budget_excluded")):
            raise ValueError("invalid explanation flags")
        if item["delivered"] and item["budget_excluded"]:
            raise ValueError("budget-excluded body counted as delivered")
    if any(type(x) is not int or x < 0 for x in tokens):
        raise ValueError("invalid token estimate")
    targets = planned["targets"]
    delivered = [item for item in explanations if item["unit_id"] in targets and item["delivered"]]
    return dict(
        **row,
        instance_ids=planned["instance_ids"],
        scope=planned["scope"],
        targets=targets,
        rank=_rank(targets, row["top5"]),
        naive_rank=_rank(targets, row["naive_top5"]),
        explained=bool(delivered) if targets else None,
        ready=any(u["ready"] and u["states"] == ["matched"] for u in delivered) if targets else None,
    )


def _controls(checks: list[dict], results: list[dict]) -> list[dict]:
    expected = []
    for check in checks:
        uid, ctx = check["unit_id"], check["conditions"]
        expected.extend([
            (uid, ctx, "matched"), (uid, {}, "unknown"), (uid, ctx | check["conflict"], "mismatch")
        ])
    controls = []
    for (uid, ctx, state), item in zip(expected, results, strict=True):
        if item["unit_id"] != uid or item["conditions"] != ctx:
            raise ValueError("unexpected applicability control")
        passed = (
            item["states"] == [state]
            and item["ready"] is (state == "matched")
            and item["delivered"] is (state != "mismatch")
        )
        controls.append(dict(**item, expected=state, passed=passed))
    return controls


def _report(raw: dict, manifest: dict, identity: dict, plan: dict, docs: set[str]) -> dict:
    if (
        raw["snapshot"] != manifest["snapshot"]
        or raw["documents"] != len(docs)
        or raw["query_engine_sha256"] != identity["query_engine_sha256"]
    ):
        raise ValueError("agent or corpus drift")
    rows = raw["rows"]
    if len(rows) != sum(map(len, plan.values())):
        raise ValueError("incomplete query denominator")
    stream = iter(rows)
    records = {
        variant: [_score(next(stream), query, docs) for query in queries]
        for variant, queries in plan.items()
    }
    return dict(
        schema="mindie-bench-unified-retrieval/2",
        **identity,
        snapshot=raw["snapshot"],
        documents=len(docs),
        corpus_revision=manifest["corpus_revision"],
        records=records,
        metrics={variant: _metrics(results) for variant, results in records.items()},
        paired_at5=_paired(**records),
        applicability=_controls(manifest["applicability"], raw["applicability"]),
        query_latency=latency_summary([row["query_sec"] for row in rows]),
        explain_latency=latency_summary([item["seconds"] for row in rows for item in row["explanations"]]),
    )


def evaluate_retrieval(agent_root: Path, suite: Path, output: Path) -> dict:
    root, suite, output = agent_root.resolve(strict=True), suite.resolve(strict=True), output.resolve()
    if output.exists() or output.is_relative_to(root) or output.is_relative_to(suite):
        raise ValueError("choose a fresh output directory outside the agent and the suite")
    public = _public(suite)
    identity = _identity(root, suite, public)
    manifest = json.loads((suite / "unified-targets.json").read_bytes(), object_pairs_hook=_unique)
    prompts = json.loads((suite / "unified-prompts.json").read_bytes(), object_pairs_hook=_unique)
    plan = _plan(manifest, prompts, public)
    docs = _verify_evidence(root, manifest, identity)
    request = dict(
        snapshot_digest=manifest["snapshot"],
        queries=[row["query"] for queries in plan.values() for row in queries],
        controls=manifest["applicability"],
    )
    with tempfile.TemporaryDirectory(prefix="mindie-retrieval-") as directory:
        home = Path(directory).resolve()
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "-c", _DISPATCH, str(root), str(_WORKER)],
            env=build_sandbox_env(home),
            cwd=home,
            input=json.dumps(request, allow_nan=False),
            encoding="utf-8", capture_output=True, timeout=300, **subprocess_window_kwargs(),
        )
    if result.returncode:
        raise ValueError(f"retrieval probe failed ({result.returncode}): {result.stderr[-900:]}")
    if _identity(root, suite, _public(suite)) != identity:
        raise ValueError("retrieval inputs changed during the run")
    raw = json.loads(result.stdout, object_pairs_hook=_unique)
    report = _report(raw, manifest, identity, plan, docs)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", report, exclusive=True)
    return report
