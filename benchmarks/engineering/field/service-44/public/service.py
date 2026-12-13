"""Two revisions of one Ascend serving job. Replay archived inputs or read a JSON list on stdin."""

import json
import sys
from pathlib import Path

from solution import solve

# Export schema of the launcher's memory admission callback. Sizes use binary units.
PROFILE = {
    "backend": "vLLM-Ascend, one BF16 GQA MoE replica, one rank per A3 die, TP = EP = len(ranks)",
    "fixed_mib": "base weights including all original experts, one MTP weight layer, scales, "
    "page tables, persistent graph pools and runtime. Excludes the four ledgers below.",
    "free_mib": "available before launch on this rank. margin_mib is additional allocator reserve.",
    "kv": "num_blocks full pages of block_size tokens for each layer. num_hidden_layers is target "
    "only. KV heads split evenly across TP. One draft layer is reused for num_speculative_tokens "
    "steps, each needs its own history in this build. No context sharding.",
    "eplb": "num_redundant_experts extra copies globally, balanced across EP. "
    "expert_mib is the device footprint of one such copy including scales across all layers.",
    "hccl": "arenas are rank-local [directions, slots per direction, metadata KiB, alignment KiB]. "
    "HCCL_BUFFSIZE is MiB per slot. Each communicator owns one aligned slab including its header.",
    "workspace": "windows by max_num_batched_tokens, including first real traffic after warmup. "
    "[phase, storage_id, begin, end, MiB] describes a view of a physical allocation active on "
    "[begin,end) within that phase. Each phase has a separate clock. All other ledgers persist.",
}

POLICY = {
    "incident": "current rank and a live phase/tick with least signed headroom after margin. "
    "delta_bytes compares that rank's four peak components with previous on identical hardware.",
    "rollback": "restore a subset of changed keys to previous. Require nonnegative headroom on "
    "every rank. Minimize summed loss then number of resets. Ties are interchangeable.",
    "headroom_bytes": "post-rollback minimum free bytes for each rank in input order, net of margin. "
    "If even a mixed launch cannot fit, both rollback and headroom_bytes are null.",
}


def replay(event):
    job = event["input"]
    plan = solve(job)
    resets = plan["rollback"]
    launch = None
    if resets is not None:
        launch = dict(job["current"])
        for name in resets:
            launch[name] = job["previous"][name]
    return {
        "id": event["id"],
        "current_launch": {"config": launch, "admission": plan},
        "recorded_device_trace": event["capture"],
    }


if __name__ == "__main__":
    events = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for record in events:
        print(json.dumps(replay(record), ensure_ascii=False))
