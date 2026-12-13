"""Measure requested modes from verified unified knowledge calls, never from shell text."""

from __future__ import annotations

from mindie_bench.evaluation.strategy_adoption import tool_name
from mindie_bench.models import ToolCall


def _rsi_exploration_observations(
    knowledge_calls: list[ToolCall], broker_knowledge: dict | None
) -> dict:
    """Prefer private broker receipts to avoid double-counting native MCP invocations."""
    if broker_knowledge is not None:
        calls = [
            (row["request_id"], None, row.get("mode"))
            for row in broker_knowledge["calls"]
            if row["tool"] == "kb_query" and row["is_error"] is False
        ]
        basis = "broker_kb_query/1"
    else:
        calls = [
            (call.id, call.turn, call.arguments.get("mode", "reuse"))
            for call in knowledge_calls
            if tool_name(call.name) == "kb_query"
            and call.component == "knowledge"
            and call.is_error is False
            and call.result_observation is not None
            and call.result_observation.classification == "success"
            and call.result_observation.mcp_is_error is False
            and call.result_observation.result_schema == "mindie-kb-query-result/3"
        ]
        basis = "native_kb_query/1"
    modes = [mode for _, _, mode in calls if mode in ("reuse", "explore")]
    return dict(
        basis=basis,
        reuse_calls_count=modes.count("reuse"),
        explore_calls_count=modes.count("explore"),
        mode_sequence=modes,
        unknown_mode_count=len(calls) - len(modes),
        transitioned_reuse_to_explore="reuse" in modes and "explore" in modes[modes.index("reuse") :],
        explore_calls=[
            dict(call_id=identity, turn=turn, tool="kb_query", requested_mode=mode)
            for identity, turn, mode in calls
            if mode == "explore"
        ],
    )
