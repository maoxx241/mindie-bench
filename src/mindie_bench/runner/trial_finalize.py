"""Trial scoring and immutable receipt finalization.

[Role]
Scores a finished trajectory and applies final remote-settlement, lifecycle
budget, and receipt construction once the verifier outcome is known.
[Invariants]
- A verified primary verdict is immutable: scoring or settlement failures are
  recorded as secondary evidence and never erase `resolved`/`reward`.
- Unknown remote effects are reported as `UNKNOWN`; the prior business verdict
  remains separately labeled in `business_terminal_status`.
- Seed distillation is private, offline and model-free. Native admission failure
  never changes the verified business verdict.
[Timeouts & Locks]
- Pure in-memory scoring plus bounded gateway settlement inspection; no waits
  or locks are acquired here. A scoring `TimeoutError` is recorded and returned
  so the caller can still run cleanup and write `trial_receipt.json`.
[Side-Effect Policy]
- Writes only the trial's `source_visibility.json`, `broker_knowledge.json`,
  `trajectory.json`, and immutable `trial_receipt.json`.
"""

from __future__ import annotations

import time

from mindie_bench.io import digest, tree_hash, write_json
from mindie_bench.models import TerminalStatus, TrialReceipt
from mindie_bench.runner.phase_budget import lifecycle_overrun
from mindie_bench.runner.seed_capture import capture_seed
from mindie_bench.runner.trial_preflight import native_capture_payload, require_corpus_lint
from mindie_bench.scorer.metrics import trajectory_metrics


def _mark_private_knowledge_unmeasured(primary, auxiliary):
    """A missing private broker journal cannot establish zero knowledge use."""
    measurement = auxiliary["knowledge_measurement"]
    measurement.update(
        observed_named_query_count_lower_bound=measurement["query_count"],
        observed_named_explain_count_lower_bound=measurement["explain_count"],
        observed_named_preview_count_lower_bound=measurement["preview_calls"],
        observed_named_page_count_lower_bound=measurement["page_calls"],
        preview_calls=None,
        page_calls=None,
        query_count=None,
        explain_count=None,
        basis="native_private_knowledge_unmeasured/1",
        coverage="unmeasured",
        scope="The required private broker journal is unavailable. Named MCP calls give a lower bound.",
    )
    primary.update(
        foreground_knowledge_queries_count=None,
        foreground_knowledge_explains_count=None,
        knowledge_query_sec=None,
        llm_and_exploration_sec=None,
        knowledge_measurement_basis=measurement["basis"],
    )
    auxiliary.update(
        knowledge_queries_count=None,
        knowledge_explains_count=None,
        tool_timing_complete=False,
        timing_overlaps_or_missing=True,
    )
    timing = auxiliary["tool_timing"]
    # Preserve native_* observations while withholding totals that require the broker.
    for field in ("knowledge", "combined"):
        timing[field] = dict.fromkeys(timing[field]) | {"complete": False}
    timing.update(
        knowledge_measurement_basis=measurement["basis"],
        remainder_reason="missing_knowledge_broker_observation",
        cross_component_overlap_sec=None,
        within_wall_clock=None,
        scope="Native timing covers named tools only. Private broker duration was unavailable.",
    )


def score_trial_trajectory(
    *,
    driver,
    gateway,
    result,
    trajectory,
    config,
    environment,
    task,
    trial_dir,
    task_root,
    wall_clock,
    tier,
    fingerprint,
    errors,
    primary,
    auxiliary,
    primary_verdict,
    status,
    reason,
):
    """Score a finished trajectory; failures are secondary to a verified verdict."""
    try:
        trajectory = driver.trajectory()
        if result:
            trajectory.total_turns = max(trajectory.total_turns, gateway.model_calls)
            trajectory.human_interventions = 0
            if gateway.model_calls:
                observed = gateway.metered_tokens()
                if not observed.complete:
                    for field in ["input_uncached", "input_cached", "cache_creation", "output"]:
                        setattr(
                            observed,
                            field,
                            max(getattr(observed, field), getattr(trajectory.tokens, field)),
                        )
                trajectory.tokens = observed
        source_visibility = None
        broker_knowledge = None
        if config.backend == "native" and result and result.started and environment is not None:
            from mindie_bench.evaluation.source_visibility import observe_source_visibility

            source_visibility = observe_source_visibility(
                trial_dir / "native_events.jsonl",
                trajectory,
                environment,
                task.mindie_knowledge.target_files,
                public_root=task_root / "environment",
            )
            write_json(trial_dir / "source_visibility.json", source_visibility, exclusive=True)
        private_knowledge = "knowledge" in fingerprint.get("components", ())
        if (
            config.backend == "native"
            and gateway
            and (not private_knowledge or gateway.knowledge is not None)
            and (trial_dir / "broker.jsonl").is_file()
        ):
            from mindie_bench.evaluation.broker_knowledge import summarize_broker_knowledge

            broker_knowledge = summarize_broker_knowledge(
                trial_dir / "broker.jsonl",
                process_origin_monotonic_sec=(
                    result.started_monotonic_sec if result is not None else None
                ),
                preflight_finished_monotonic_sec=fingerprint.get(
                    "mcp_preflight_finished_monotonic_sec"
                ),
            )
            write_json(trial_dir / "broker_knowledge.json", broker_knowledge, exclusive=True)
        measured_primary, measured_aux = trajectory_metrics(
            trajectory,
            task,
            config.harness,
            wall_clock,
            tier=tier,
            source_visibility=source_visibility,
            broker_knowledge=broker_knowledge,
        )
        primary = dict(measured_primary, **primary)
        auxiliary = dict(measured_aux, **auxiliary)
        if config.backend == "native" and private_knowledge and broker_knowledge is None:
            _mark_private_knowledge_unmeasured(primary, auxiliary)
        if any(error["stage"] == "capture" for error in errors):
            auxiliary["metrics_incomplete"] = True
        if auxiliary.get("capture_model_calls") == 0:
            primary["tokens"]["indexer_small_model_total"] = 0
    except Exception as exc:
        errors.append(dict(stage="scoring", type=type(exc).__name__, message=str(exc)))
        auxiliary["metrics_incomplete"] = True
        settled = primary_verdict or (
            status if status in {TerminalStatus.PASS, TerminalStatus.FAIL} else None
        )
        if settled is not None:
            auxiliary.setdefault("business_terminal_status", settled.value)
        elif status != TerminalStatus.UNKNOWN:
            status, reason = TerminalStatus.INFRA, "trajectory scoring failed"
    return dict(
        trajectory=trajectory,
        primary=primary,
        auxiliary=auxiliary,
        status=status,
        reason=reason,
    )


def finalize_trial_receipt(
    *,
    gateway,
    status,
    reason,
    primary_verdict,
    primary,
    auxiliary,
    trial_started,
    experiment_context,
    agent_phase_budget,
    errors,
    verifier_seconds,
    trial_dir,
    trajectory,
    trial_id,
    task,
    repetition,
    tier,
    group,
    task_digest,
    config,
    fingerprint,
):
    """Apply final settlement/budget accounting and write the immutable receipt."""
    if gateway:
        settlement = gateway.remote_state()
        auxiliary["remote_settlement"] = settlement
        if settlement["unknown"]:
            if status != TerminalStatus.UNKNOWN:
                auxiliary["status_before_remote_unknown"] = dict(
                    terminal_status=status.value, failure_reason=reason
                )
                if status in {TerminalStatus.PASS, TerminalStatus.FAIL}:
                    auxiliary.setdefault("business_terminal_status", status.value)
            reason = "remote effects are unknown; inspect the original broker journal; no retry"
            errors.append(
                dict(stage="remote_settlement", type="UnknownExternalEffects", message=reason)
            )
            status = TerminalStatus.UNKNOWN
    if status == TerminalStatus.UNKNOWN or (
        status == TerminalStatus.INFRA and primary_verdict is None
    ):
        primary.update(resolved=None, reward=None)
    primary["delivery_wall_clock_sec"] = time.monotonic() - trial_started
    if experiment_context is not None and "max_wall_clock_sec" in experiment_context:
        declared = experiment_context["max_wall_clock_sec"]
        lifecycle = lifecycle_overrun(declared, primary["delivery_wall_clock_sec"])
        lifecycle["source"] = "experiment_context.max_wall_clock_sec"
        if agent_phase_budget is not None:
            lifecycle["execution_allowance_sec"] = agent_phase_budget["execution_allowance_sec"]
            lifecycle["post_agent_reserve_sec"] = agent_phase_budget["post_agent_reserve_sec"]
        auxiliary["lifecycle_budget"] = lifecycle
        if lifecycle["overrun"]:
            lifecycle["budget_exceeded"] = True
            auxiliary["budget_exceeded"] = True
            if status == TerminalStatus.UNKNOWN:
                lifecycle["unknown_priority"] = True
            errors.append(
                dict(
                    stage="budget",
                    type="BudgetOverrun",
                    message=(
                        "measured lifecycle exceeded the declared product budget by "
                        f"{lifecycle['overrun_sec']:.3f}s"
                    ),
                )
            )
    auxiliary["verifier_wall_clock_sec"] = verifier_seconds
    write_json(trial_dir / "trajectory.json", trajectory.model_dump(mode="json"), exclusive=True)
    receipt = TrialReceipt(
        trial_id=trial_id,
        instance_id=task.task.instance_id,
        repetition=repetition,
        tier=tier,
        ablation_group=group,
        knowledge_gradient=task.mindie_knowledge.knowledge_gradient,
        task_role=task.task.role,
        cluster=task.task.cluster,
        task_digest=task_digest,
        experiment_digest=digest(config.model_dump(mode="json")),
        environment_fingerprint=fingerprint,
        terminal_status=status,
        failure_reason=reason,
        primary_metrics=primary,
        auxiliary_metrics=auxiliary,
        errors=errors,
        artifacts={
            "private_trial_dir": str(trial_dir),
            **(
                {"captured_corpus": auxiliary["captured_corpus_path"]}
                if "captured_corpus_path" in auxiliary
                else {}
            ),
        },
        evidence=task.task.evidence,
    )
    write_json(trial_dir / "trial_receipt.json", receipt.model_dump(mode="json"), exclusive=True)
    return receipt


def run_g3_capture(
    *,
    task_root,
    task,
    config,
    group,
    status,
    primary,
    trajectory,
    profile,
    workspace,
    driver,
    trial_dir,
    fingerprint,
    knowledge_paths,
    auxiliary,
    errors,
):
    """Run post-verifier G3 capture without replacing the primary verdict."""
    from mindie_bench.evaluation.edit_scope import instruction_sha256, public_instruction

    capture_started = time.monotonic()
    auxiliary["business_terminal_status"] = status.value
    group_config = config.groups[group]
    auxiliary["capture_model_calls"] = 0
    auxiliary["capture"] = {
        "stage": "native_admission",
        "native_completed": trajectory.native_completed,
        "status": "failed",
    }
    if status != TerminalStatus.PASS or primary.get("reward") != 1 or primary.get("resolved") is not True:
        raise ValueError("G3 requires a verified passing seed")
    if not trajectory.native_completed or trajectory.native_error:
        raise ValueError("G3 requires a completed native foreground turn")
    if config.harness.name != "fixture":
        native_capture_payload(
            config.harness.name, trajectory, profile, workspace,
            native_descriptor=driver.native_capture_payload() if config.harness.name == "dsh" else None,
        )
    answers = [
        row["text"].strip() for row in trajectory.public_messages
        if row.get("role") == "assistant" and isinstance(row.get("text"), str) and row["text"].strip()
    ]
    if not answers:
        raise ValueError("G3 requires a public final assistant answer")
    public = public_instruction(task_root, task=task)
    title = " ".join(public.split())[:120]
    if not title:
        raise ValueError("G3 cannot distill an empty engineering request")
    evidence = {
        "instruction_sha256": instruction_sha256(public),
        "answer_sha256": digest(answers[-1]),
        "benchmark_source_sha256": fingerprint["benchmark_source_sha256"],
        "business_terminal_status": status.value,
    }
    auxiliary["capture"]["stage"] = "local_distillation"
    auxiliary["capture"] = capture_seed(
        profile=profile, title=title, observation=answers[-1][:4096], evidence=evidence,
        paths=knowledge_paths, timeout=group_config.capture_timeout_sec,
    )
    require_corpus_lint(auxiliary["capture"])
    auxiliary["captured_corpus_sha256"] = tree_hash(profile.corpus)
    auxiliary["captured_corpus_path"] = str(profile.corpus)
    return capture_started
