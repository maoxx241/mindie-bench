"""Replay the two-host deployment broker against archived or stdin JSON quotes."""

import json
import sys
from pathlib import Path

from solution import solve

# Local launch policy for this checkpoint and cluster. A quote prices only the leased boards.
PLACEMENT = {
    "devices": "[Phy-ID, physical board ID, free MiB] in each node's current allocation. "
    "Every die is exclusive. Charge the node's hourly_cents per occupied physical board.",
    "workers": "Identical TP/PP replicas with role all, or exactly one P and one D on separate nodes. "
    "Stages are [node, [[Phy-ID, peak MiB], ... in TP order]]. "
    "TP stays on one node. PP stages use distinct nodes. PD uses PP=1 and P-TP >= D-TP. "
    "Split query heads and KV heads evenly over TP, layers evenly over PP.",
    "capacity": "Each rank needs its entire replayed peak plus reserve_mib on that die.",
    "connector": "BF16 GQA, contiguous rank-ordered KV head shards, no replication. "
    "pulls lists the P ranks feeding each D rank, once each. "
    "Mooncake full remote hit with truncated prefill. D executes the final prompt token for logits.",
}

GATEWAY = {
    "loads": "Each class is [requests, prompt tokens, fixed output tokens]. "
    "Identical prompts and sampling across quotes. Every run is a synchronized post-warmup replay.",
    "rows": "[class, multiplicity, output tokens, first ms, last ms, digest match, transfer]. "
    "Rows compress identical completions. Times are per request from arrival, including handoff. "
    "Require complete class counts, exact lengths, correct outputs and timings within wall_ms.",
    "transfer": "Per request [remote prompt tokens, received bytes, local recompute tokens]. "
    "Full hits only, no fallback. Both pulls and transfer are null for integrated workers.",
    "slo": "TTFT and mean TPOT must both meet the load limits for a good request. "
    "A one-token reply has no decode intervals. Each load requires min_permille good requests "
    "and min_tps good output tokens/s over the entire gateway wall clock.",
    "audit": "One code per quote. Gate in order: placement, capacity, trace (coverage, length, "
    "digest and clock checks), connector (pulls and transfer), then "
    "either violated service limit (slo or rate). Use ready only after every gate passes.",
    "choice": "Among ready quotes minimize rental per good output token for the prescribed "
    "number of repeats of each run. Pay for all workers throughout. Break ties by hourly rent. "
    "Any remaining tie is acceptable. Return null when nothing qualifies.",
    "runs": "Winning quote's [good requests, good output tokens, wall_ms] per load before repeats.",
}


def replay(event):
    payload = event["input"]
    answer = solve(payload)
    pick = answer["choice"]
    workers = None
    if pick is not None:
        workers = next(c["workers"] for c in payload["quotes"] if c["id"] == pick["id"])
    return {
        "id": event["id"],
        "current_launch": {"workers": workers, "quote": answer},
        "recorded_device_trace": event["capture"],
    }


if __name__ == "__main__":
    requests = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for request in requests:
        print(json.dumps(replay(request), ensure_ascii=False))
