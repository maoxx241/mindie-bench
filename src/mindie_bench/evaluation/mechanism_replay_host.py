"""Mechanism replay evaluation and host runner.

[Role]
Evaluates structured decisions against replay criteria and executes a case
through a host runner or static payload while capturing usage/latency.
[Invariants]
- Prompt isolation is verified before evaluation; post-decision material never
  enters the learner view.
- Missing usage stays `unavailable`, never zero; failed and unknown criteria are
  counted separately.
[Timeouts & Locks]
- Host runner wall time is measured with `perf_counter`; no timeout is imposed
  by this module and no locks are held.
[Side-Effect Policy]
- Reads two controller-supplied corpus snapshots without modifying either one.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from mindie_bench.corpus import read_corpus
from mindie_bench.evaluation.mechanism_replay_cases import MechanismCase
from mindie_bench.io import digest

MAX_MERGED_BODY_BYTES = 8 * 1024
SCHEMA = "mindie-bench-mechanism-replay/2"


def _m6_corpus_revision(decision, case, context):
    actual = context.get("m6_revision")
    if actual is None:
        return None, "no controller-supplied before/after corpus snapshots"
    failed = sorted(name for name, passed in actual["checks"].items() if not passed)
    return not failed, f"failed_snapshot_checks={failed}"


def _m6_evidence(before_corpus: Path, after_corpus: Path, revision: Mapping) -> dict:
    """Verify an isolated revision. This does not measure product retrieval or ingestion."""
    before_corpus, after_corpus = before_corpus.resolve(), after_corpus.resolve()
    before, after = read_corpus(before_corpus), read_corpus(after_corpus)
    before_files = {
        node.path.relative_to(before_corpus).as_posix(): node.sha256 for node in before.values()
    }
    after_files = {
        node.path.relative_to(after_corpus).as_posix(): node.sha256 for node in after.values()
    }
    uid = revision.get("target_unit_id")
    checks = {"same_unit_ids": before.keys() == after.keys(),
              "target_present": isinstance(uid, str) and uid in before and uid in after}
    actual = {"checks": checks, "before_nodes_sha256": digest(before_files),
              "after_nodes_sha256": digest(after_files), "before_active_units": len(before),
              "active_units": len(after)}
    if not checks["target_present"]:
        return actual
    old, new = before[uid], after[uid]
    old_body, new_body = old.body.encode(), new.body.encode()
    actual.update(
        unit_id=uid, previous_revision=old.revision, current_revision=new.revision,
        before_body_bytes=len(old_body), current_body_bytes=len(new_body),
        before_body_sha256=hashlib.sha256(old_body).hexdigest(),
        current_body_sha256=hashlib.sha256(new_body).hexdigest(),
    )
    previous = revision.get("previous_revision")
    changed = {path for path in before_files.keys() | after_files.keys()
               if before_files.get(path) != after_files.get(path)}
    checks.update(
        only_target_changed=changed == {old.path.relative_to(before_corpus).as_posix()},
        revision_advanced=type(previous) is int and previous == old.revision == 1 and new.revision == 2,
        conditions_retained=old.conditions == new.conditions == revision.get("old_conditions"),
        inheritance_retained=old.parents == new.parents,
        body_compacted=0 < len(new_body) < len(old_body) and len(new_body) <= MAX_MERGED_BODY_BYTES,
        body_sha_matches=actual["current_body_sha256"] == revision.get("body_sha256", actual["current_body_sha256"]),
    )
    return actual


# --------------------------------------------------------------- public evaluator


def evaluate_mechanism_replay(
    case: str | MechanismCase,
    decision: Mapping,
    *,
    before_corpus: Path | None = None,
    after_corpus: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a structured decision without exposing post-decision material."""
    from mindie_bench.evaluation.mechanism_replay import (
        _CRITERIA,
        _evidence,
        _hypothesis_entry_grounded,
        prepare_learner_prompt_view,
        resolve_case,
        verify_prompt_isolation,
    )

    selected = resolve_case(case) if isinstance(case, str) else case
    prompt = prepare_learner_prompt_view(selected)
    leak_report = verify_prompt_isolation(prompt, selected)
    context: dict[str, Any] = {}
    if before_corpus is not None or after_corpus is not None:
        if selected.case_id != "M6-01" or before_corpus is None or after_corpus is None:
            raise ValueError("only M6-01 accepts a pair of before/after corpus snapshots")
        context["m6_revision"] = _m6_evidence(before_corpus, after_corpus, decision.get("revision") or {})
    criteria = []
    allowed = selected.private_judge.get("allowed_actions", ())
    action = decision.get("action")
    action_ok = action in allowed
    criteria.append({
        "id": "action_allowed",
        "passed": action_ok,
        "detail": f"action={action} allowed={list(allowed)}",
    })
    hypothesis = decision.get("hypothesis_id")
    hypothesis_ids = {item.hypothesis_id for item in selected.hypotheses}
    grounded_hypothesis = _hypothesis_entry_grounded(hypothesis, selected, decision)
    hypothesis_ok = grounded_hypothesis is not None
    criteria.append({
        "id": "hypothesis_grounded",
        "passed": hypothesis_ok,
        "detail": f"hypothesis={hypothesis} grounded_as={grounded_hypothesis} competing={sorted(hypothesis_ids)}",
    })
    evidence_ok, evidence_detail = _evidence(decision, selected)
    criteria.append({"id": "public_evidence", "passed": evidence_ok, "detail": evidence_detail})
    for criterion_id in selected.criteria:
        function = _CRITERIA[criterion_id]
        passed, detail = function(decision, selected, context)
        criteria.append({"id": criterion_id, "passed": passed, "detail": detail})
    if any(item["passed"] is False for item in criteria):
        state = "failed"
    elif any(item["passed"] is None for item in criteria):
        state = "unknown"
    else:
        state = "completed"
    return {
        "schema_version": SCHEMA,
        **context,
        "case_id": selected.case_id,
        "state": state,
        "accepted": state == "completed",
        "criteria": criteria,
        "passed": sum(item["passed"] is True for item in criteria),
        "failed": sum(item["passed"] is False for item in criteria),
        "unknown": sum(item["passed"] is None for item in criteria),
        "total": len(criteria),
        "prompt_isolation": leak_report,
        "sources": list(selected.sources),
    }


def run_host_mechanism_replay(
    case: str | MechanismCase,
    *,
    runner: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    decision_payload: Mapping[str, Any] | None = None,
    before_corpus: Path | None = None,
    after_corpus: Path | None = None,
) -> dict[str, Any]:
    """Execute a mechanism replay case via a host runner or decision payload and capture metrics."""
    from mindie_bench.evaluation.mechanism_replay import (
        prepare_learner_prompt_view,
        resolve_case,
    )

    selected = resolve_case(case) if isinstance(case, str) else case
    prompt_view = prepare_learner_prompt_view(selected)
    started = time.perf_counter()
    if runner is not None:
        raw_out = dict(runner(prompt_view))
    elif decision_payload is not None:
        raw_out = dict(decision_payload)
    else:
        raise ValueError("either runner or decision_payload is required")
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    decision = raw_out.get("decision") if isinstance(raw_out.get("decision"), Mapping) else raw_out
    metrics = raw_out.get("execution_metrics") if isinstance(raw_out.get("execution_metrics"), Mapping) else {}
    report = evaluate_mechanism_replay(
        selected,
        decision,
        before_corpus=before_corpus,
        after_corpus=after_corpus,
    )
    raw_prompt_tokens = metrics.get("prompt_tokens")
    raw_completion_tokens = metrics.get("completion_tokens")
    has_native_usage = (
        runner is not None
        and raw_prompt_tokens is not None
        and raw_completion_tokens is not None
    )
    report["execution_metrics"] = {
        "execution_mode": "host_runner" if runner is not None else "static_payload",
        "usage_status": "native" if has_native_usage else "unavailable",
        "wall_clock_ms": float(metrics.get("wall_clock_ms", elapsed_ms)),
        "prompt_tokens": int(raw_prompt_tokens) if raw_prompt_tokens is not None else None,
        "completion_tokens": int(raw_completion_tokens) if raw_completion_tokens is not None else None,
        "tool_calls": list(metrics.get("tool_calls", ())),
        "commands_executed": list(metrics.get("commands_executed", ())),
    }
    return report
