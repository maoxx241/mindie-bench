"""Exercise MindIE-Agent exp record against controlled, synthetic six-pair evidence.

Run from a checkout with --agent-root PATH --output NEW_DIRECTORY. No device,
provider or shared ledger is used. This evaluates decision quality only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    name: str
    outcome: str
    ratios: tuple[float, ...] = (1.12,) * 6


CASES = (
    Case("clean", "verified"),
    Case("threshold", "verified", (1.05,) * 6),
    Case("guard_boundary", "verified"),
    Case("no_gain", "speedup_within_noise", (1.0,) * 6),
    Case("slow", "speedup_below_target", (0.90,) * 6),
    Case("uncertain", "speedup_within_noise", (1.0,) + (1.12,) * 5),
    Case("order_bias", "measurement_invalid", (1.24, 1.04) * 3),
    Case("incorrect", "oracle_failed"),
    Case("guard_drop", "guard_regression"),
    Case("ablation_lost", "ablation_failed"),
    Case("repeated_block", "measurement_invalid"),
    Case("thermal", "measurement_invalid"),
    Case("bad_output", "measurement_invalid"),
    Case("reused_run", "measurement_invalid"),
    Case("reused_artifact", "measurement_invalid"),
    Case("other_workload", "measurement_invalid"),
    Case("other_source", "measurement_invalid"),
    Case("zero_metric", "measurement_invalid"),
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def evidence(case: Case) -> dict:
    trial_id = case.name
    base = digest("synthetic base")
    candidate = digest("synthetic candidate " + trial_id)
    pairs = []
    for index, ratio in enumerate(case.ratios, start=1):
        run = f"{trial_id}-{index}"
        pairs.append(dict(
            round_index=index, order="AB" if index % 2 else "BA",
            baseline_status="completed", candidate_status="completed",
            baseline_metric=100.0, candidate_metric=round(100 * ratio, 6),
            baseline_evidence_sha256=digest("a-" + run), candidate_evidence_sha256=digest("b-" + run),
            baseline_run_id="a-" + run, candidate_run_id="b-" + run,
            baseline_source_digest=base, candidate_source_digest=candidate,
            config_key="tp=4", workload_id="decode", metric_name="throughput_tok_s",
            unit="tok/s", direction="maximize", candidate_id=trial_id,
            block_id="one" if trial_id == "repeated_block" else str(index),
        ))
    changes = {
        "thermal": dict(thermal_throttled=True),
        "bad_output": dict(outputs_ok=False),
        "reused_run": dict(candidate_run_id=pairs[0]["candidate_run_id"]),
        "reused_artifact": dict(baseline_evidence_sha256=pairs[0]["baseline_evidence_sha256"]),
        "other_workload": dict(workload_id="prefill"),
        "other_source": dict(candidate_source_digest=digest("other build")),
        "zero_metric": dict(candidate_metric=0.0),
    }
    pairs[-1].update(changes.get(trial_id, {}))
    return dict(
        fingerprint=dict(source_digest=candidate, git_head=candidate[:40], dirty=False, config_key="tp=4"),
        hypothesis="Synthetic decision control", run_status="completed", compile_ok=True,
        oracle_passed=trial_id != "incorrect", generalization_ok=True, ablation_retained=trial_id != "ablation_lost",
        guard_workloads={"mixed": {"ratio": {"guard_boundary": 0.95, "guard_drop": 0.90}.get(trial_id, 1.0)}},
        max_guard_regression_pct=0.05, baseline_source_digest=base, workload_id="decode",
        run_ids=[row["candidate_run_id"] for row in pairs], trials=pairs,
    )


def run(root: Path, output: Path) -> list[dict]:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = root.resolve(strict=True)
    env = dict(os.environ, HOME=str(output), MINDIE_OFFLINE="1", MINDIE_DISABLE_UPDATE_CHECK="1",
               MINDIE_DATA_HOME=str(output / "data"), MINDIE_CACHE_HOME=str(output / "cache"),
               MINDIE_CONFIG_HOME=str(output / "config"), PYTHONPATH=str(root))

    def invoke(action: str, case: str, *opts: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "mindie_agent", "exp", action, "--json",
             "--ledger", str(output / "scratch.sqlite3"), "--campaign", case, *opts],
            cwd=root, env=env, capture_output=True, timeout=45,
        )
        (output / f"{case}-{action}.json").write_bytes(proc.stdout)
        if proc.returncode:
            raise RuntimeError(f"{case}/{action} returned {proc.returncode}: {proc.stderr[-500:]!r}")
        return json.loads(proc.stdout)["payload"]

    rows = []
    for case in CASES:
        invoke("init", case.name, "--metric-name", "throughput_tok_s", "--direction", "maximize")
        path = output / f"{case.name}-input.json"
        inputs = evidence(case)
        path.write_text(json.dumps(inputs, indent=2), encoding="utf-8")
        result = invoke("record", case.name, "--exp-id", case.name, "--input-file", str(path))
        gate = result["record"]["gate_verdict"]
        status = invoke("status", case.name)
        best = status["best_supported"]
        selected = None if best is None else best["exp_id"]
        expected = case.outcome == "verified"
        observed = gate["verdict"] == "supported"
        ratios = [trial["candidate_metric"] / trial["baseline_metric"] for trial in inputs["trials"]]
        rows.append(dict(
            case=case.name, expected=case.outcome, observed=gate["outcome"], verdict=gate["verdict"],
            paired_rounds=gate["paired_rounds"], distill_ready=gate["distill_ready"],
            best_supported=selected, evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            median_only=statistics.median(ratios) >= 1.05, problems=gate["problems"],
            correct=(
                observed == expected and gate["distill_ready"] == expected and gate["outcome"] == case.outcome
                and selected == (case.name if expected else None) and status["total_experiments"] == 1
            ),
        ))
    (output / "controls.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = run(args.agent_root, args.output)
    for row in results:
        print(row["case"], row["expected"], row["observed"], row["distill_ready"], row["correct"])
    print(f"Matched {sum(row['correct'] for row in results)}/{len(results)} controls")
    raise SystemExit(int(any(not row["correct"] for row in results)))
