"""Isolated, offline seed distillation and independent feed readback using MindIE-Agent."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


def _distill(root: Path, payload: dict) -> dict:
    from mindie_agent.core.consent import ConsentTier, write_consent
    from mindie_agent.knowledge.api import QuickDistillInput
    from mindie_agent.knowledge.distill import run_distill, scaffold_distill_proposal

    # This workspace has exactly one evidence file. It is private to this trial,
    # never the user's project, candidate workspace, home directory or live KB.
    workspace, config = root / "milestone", root / "config"
    workspace.mkdir()
    config.mkdir()
    evidence = workspace / "observation.json"
    evidence.write_text(json.dumps(payload["evidence"], sort_keys=True), encoding="utf-8")
    write_consent(
        tier=ConsentTier.LOCAL_ONLY,
        project_roots=[str(workspace)],
        require_explicit_scope=True,
        updated_by="mindie-bench",
        config_home=config,
    )
    materials, proposal = scaffold_distill_proposal(
        QuickDistillInput(
            title=payload["title"],
            observation=payload["observation"],
            evidence_paths=(str(evidence),),
            workspace_root=str(workspace),
        )
    )
    result = run_distill(
        task_state="verified_milestone", workspace_root=workspace, proposal=proposal,
        materials=materials, model_mode="off", kb_root=root / "kb", config_home=config,
    )
    if (
        result.ok is not True or result.action != "written" or result.origin_tier != "local-only"
        or result.model_calls != 0 or len(result.written_refs) != 1
    ):
        raise ValueError(f"local seed distillation did not write one unit: {result.reason}")
    return {
        "ref": result.written_refs[0],
        "redaction_hits": result.redaction_hits,
        "snapshot_digest": result.snapshot_digest,
    }


def _readback(root: Path, feed: Path, payload: dict) -> dict:
    from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest
    from mindie_agent.knowledge.query_engine import create_read_engine

    engine = create_read_engine(
        feeds_root=feed, local_root=root / "empty-local", snapshots_dir=root / "new-snapshots"
    )
    ref = payload["ref"]
    navigation = engine.kb_query(
        KbQueryRequest(query=payload["title"], intent="reference", navigation_only=True)
    )
    rank = next((i for i, row in enumerate(navigation.cards, 1) if row.ref == ref), None)
    result = engine.kb_explain(KbExplainRequest(refs=(ref,), intent="reference"))
    if rank is None or len(result.units) != 1 or result.units[0].ref != ref:
        raise ValueError("projected seed was not retrievable by the independent feed consumer")
    body = result.units[0].body.strip()
    if not body:
        raise ValueError("seed readback contained no body")
    return {"ref": ref, "rank": rank, "body_sha256": hashlib.sha256(body.encode()).hexdigest()}


def main() -> None:
    root = Path.cwd()
    feed = Path(os.environ["MINDIE_KB_FEEDS_ROOT"]).resolve(strict=True)
    payload = json.load(sys.stdin)
    if sys.argv[1] == "distill":
        receipt = _distill(root, payload)
    elif sys.argv[1] == "readback":
        receipt = _readback(root, feed, payload)
    else:
        raise ValueError("unknown local capture operation")
    print(json.dumps(receipt, allow_nan=False))


if __name__ == "__main__":
    main()
