"""Local edit restrictions of the historical vLLM-Ascend L2 judges.

[Role] Enforce the judges' ALLOWED_FILES / ALLOWED_PREFIXES on a Git-free projection.
[Invariants] Knowledge target hints alone never imply an edit restriction.
[Timeouts & Locks] Pure filtering of the controller's owned worktree inventory.
[Side-Effect Policy] No workspace changes. Scope rules stay in the runner fingerprint.
"""

from __future__ import annotations

from dataclasses import dataclass

from mindie_bench.models import TaskSpec

# Frozen historical judges skipped their Git checks in plain source projections.
# Keep their archived tasks and evidence unchanged. Only the listed judges restrict edits.
_TARGETS_ONLY = {
    "vllm-ascend-async-scheduling-kv-vram-budget-zh",
    "vllm-ascend-eplb-and-chunked-prefill-skew-zh",
    "vllm-ascend-fia-mtp-plog-cascade-triage-zh",
    "vllm-ascend-graph-fusion-pass-ub-roofline-zh",
    "vllm-ascend-kda-varlen-chunk-eval-zh",
    "vllm-ascend-kda-varlen-chunk-seed-zh",
    "vllm-ascend-mla-prolog-rope-kvcache-fusion-rsi-zh",
    "vllm-ascend-sampler-triton-topk-unfiltered-zh",
}
_TARGETS_AND_TESTS = {
    "vllm-ascend-mla-decode-profiler-sim-structure-zh",
    "vllm-ascend-modelslim-quant-header-preflight-zh",
    "vllm-ascend-mooncake-kv-p2p-asymmetric-tp-zh",
    "vllm-ascend-observability-crash-redaction-and-outbox-zh",
    "vllm-ascend-profiler-straggler-and-hbm-reconcile-zh",
}


@dataclass(frozen=True)
class EditScope:
    files: tuple[str, ...]
    prefixes: tuple[str, ...] = ()

    def rejected(self, changed: list[str]) -> list[str]:
        return [
            path for path in changed if path not in self.files and not path.startswith(self.prefixes)
        ]


def local_edit_scope(task: TaskSpec) -> EditScope | None:
    name = task.task.instance_id
    files = tuple(task.mindie_knowledge.target_files)
    if name in _TARGETS_ONLY:
        return EditScope(files)
    if name in _TARGETS_AND_TESTS:
        return EditScope(files, ("tests/",))
    if name == "vllm-ascend-multi-die-topology-and-cpu-binding-zh":
        return EditScope(files, ("tests/", "docs/"))
    if name == "vllm-ascend-dspark-mtp-aclgraph-d2h-rsi-zh":
        return EditScope(
            (),
            (
                "vllm_ascend/worker/v2/spec_decode/dspark/",
                "vllm_ascend/worker/v2/spec_decode/dflash/",
                "tests/",
            ),
        )
    return None
