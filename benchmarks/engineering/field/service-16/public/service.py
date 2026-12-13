"""vLLM-Ascend hybrid model. Replay the saved load mix or read a JSON batch with --stdin."""

import json
import sys
from pathlib import Path

from solution import solve

MODEL = {
    "runner": "vLLM-Ascend greedy MTP with recurrent state, one physical draft layer",
    "draft_cache": "slots are distinct addressable KV regions, numbered from zero",
    "checkpoints": "one state bank per request, indexed by verified target query position starting at zero",
    "graph": "null for eager, otherwise fixed ACLGraph entry, static pool and maximum token rows per runner",
    "activation": "load a single profile for the whole workload, no recapture or runtime fallback",
}
COUNTERS = {
    "output": "full validation sequence digest at a fixed generation length",
    "reference": "target-only greedy digest on the same requests",
    "target_ids": "counterfactual target predictions along each draft path including the bonus position",
    "draft_ids": "proposals per request in generation order, no EOS in these windows",
    "timers": "consecutive on-device and postprocessing intervals of one synchronized batch, in us",
    "coverage": "each shape needs a complete measured cycle and matching validation output",
}
DASHBOARD = {
    "engine": "profile id with maximum verified output throughput for the fixed demand mix",
    "draft_kv_slots": "region selected for each draft invocation in order",
    "frames": "per-shape cycle_us, emitted token_ids, updated seq_lens and committed checkpoint per request",
    "gain_bps": "floor of relative throughput improvement over next_n=0 in basis points",
}


def replay(event):
    payload = event["input"]
    result = solve(payload)
    selected = next(p for p in payload["profiles"] if p["id"] == result["engine"])
    requested = elapsed = 0
    for name, shape in payload["traffic"].items():
        frame = result["frames"][name]
        requested += shape["demand_tokens"]
        elapsed += shape["demand_tokens"] * frame["cycle_us"] / sum(map(len, frame["token_ids"]))
    return {
        "id": event["id"],
        "installed_graph": selected["graph"],
        "proposal": result,
        "forecast_outputs_per_s": round(1_000_000 * requested / elapsed, 3),
        "recorded_control": event["capture"],
    }


if __name__ == "__main__":
    batches = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for event in batches:
        print(json.dumps(replay(event), ensure_ascii=False))
