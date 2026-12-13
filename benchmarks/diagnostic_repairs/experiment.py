"""Exercise independent CLI sessions, persisted measurements and actual local KB files."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from contextlib import closing

import yaml
from exp_gate import Case, evidence


def exercise(run):
    ledger = run.root / "observations.db"
    kb = run.root / "kb"
    cfg = run.root / "config"
    workspace = run.root / "project"
    workspace.mkdir()

    def cli(action, *args):
        result = run.call([
            sys.executable, "-B", "-m", "mindie_agent", "exp", action,
            "--ledger", ledger, "--campaign", "batch", "--json", *args,
        ])
        return result.returncode, json.loads(result.stdout)

    def promote(name, *args):
        return cli(
            "promote-to-kb", "--exp", name, "--kb-root", kb, "--config-home", cfg,
            "--workspace-root", workspace, "--title", "Batch decode at fixed shape",
            "--root-cause", "Allocations repeated within the iteration.",
            "--fix", "Reuse a preallocated batch workspace.", *args,
        )

    code, _ = cli("init", "--metric-name", "throughput_tok_s", "--direction", "maximize")
    run.check("start", code == 0)
    inputs = {}
    for name in ("thermal", "reused_run", "guard_drop", "masked", "alias", "single", "clean", "ablation"):
        item = evidence(Case(name, "verified"))
        if name != "ablation":
            item.pop("ablation_retained")
        if name in ("single", "alias"):
            extra = dict(round_index=7, order="AB", status="unpaired", baseline_metric=110, candidate_metric=None)
            if name == "alias":
                extra["pr_ms"] = 97
            item["trials"].append(extra)
        if name == "masked":
            item["guard_workloads"] = {"passed": True, "name": {"passed": False}}
        path = run.root / (name + ".json")
        path.write_text(json.dumps(item), encoding="utf-8")
        inputs[name] = (path, hashlib.sha256(path.read_bytes()).hexdigest(), item["fingerprint"]["source_digest"])
        code, reply = cli("record", "--exp-id", name, "--input-file", path)
        if name in ("alias", "masked"):
            run.check(name + "_rejected", code == 2 and reply.get("error_code") == "VALIDATION_ERROR")
            continue
        eligible = name in ("single", "clean", "ablation")
        if code != 0:
            run.check(name + "_recorded", False)
            continue
        gate = reply["payload"]["record"]["gate_verdict"]
        run.check(name + "_gate", (gate["verdict"] == "supported") == eligible and gate["distill_ready"] is eligible)
        if name == "single":
            run.check("single_count", gate["paired_rounds"] == 6 and len(reply["payload"]["record"]["trials"]) == 7)
        if name == "guard_drop":
            code, status = cli("status")
            run.check("no_false_winner", code == 0 and status["payload"]["best_supported"] is None)

    code, verified = cli("verify", "--exp-id", "single")
    run.check("single_reopened", code == 0 and verified["payload"]["distill_ready"] is True)
    code, denied = promote("clean")
    run.check("consent", code == 10 and denied.get("error_code") == "CONSENT_DENIED" and not list(kb.rglob("*.md")))
    consent = run.api(
        "from mindie_agent.core.consent import ConsentTier, write_consent\n"
        "from pathlib import Path\n"
        "write_consent(tier=ConsentTier.LOCAL_ONLY, project_roots=(sys.argv[1],),"
        " updated_by='diagnostic', config_home=Path(sys.argv[2]))",
        workspace, cfg,
    )
    run.check("local_permission", consent.returncode == 0)
    code, rejected = promote("ablation", "--allow-unverified")
    run.check(
        "independent_evidence", code == 2 and rejected.get("error_code") == "DISTILL_REJECTED"
        and not list(kb.rglob("*.md")),
    )
    code, reply = promote("clean")
    files = list((kb / "local").rglob("*.md"))
    run.check("promotion", code == 0 and len(files) == 1)
    if code == 0 and len(files) == 1:
        unit = yaml.safe_load(files[0].read_text(encoding="utf-8").split("---", 2)[1])
        candidate = reply["payload"]["candidate"]
        _, sha, source = inputs["clean"]
        refs = ["exp_evidence:sha256:" + sha]
        run.check(
            "single_observation",
            unit["evidence_strength"] == "single_observation" and candidate.get("ablation_receipt") is None
            and unit["provenance"].get("ablation_receipt") is None
            and unit["provenance"]["evidence_refs"] == candidate["evidence_refs"] == refs
            and unit["provenance"]["source_digest"].removeprefix("sha256:") == source,
        )

    run.check("input_custody", all(hashlib.sha256(p.read_bytes()).hexdigest() == sha for p, sha, _ in inputs.values()))
    # Change only the derived count in a scratch ledger. Preserve every original trial.
    with closing(sqlite3.connect(ledger)) as db:
        with db:
            db.execute(
                "UPDATE experiments SET gate_detail_json=json_set(gate_detail_json, '$.paired_rounds', 5) "
                "WHERE exp_id='clean'"
            )
    code, result = cli("verify", "--exp-id", "clean")
    run.check("stale_summary", code == 3 and result["payload"]["distill_ready"] is False)
    path, _, _ = inputs["single"]
    path.write_bytes(path.read_bytes() + b"\n")
    code, result = cli("verify", "--exp-id", "single")
    run.check("changed_evidence", code == 3 and result.get("error_code") == "EXP_EVIDENCE_UNVERIFIED")
