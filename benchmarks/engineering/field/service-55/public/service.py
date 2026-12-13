"""MoE serving canary. Replay the saved window or read a JSON batch with --stdin."""

import json
import sys
from pathlib import Path

from solution import solve

# One node -> two identical nodes, same requests, one local TP shard, fixed expert partition.
TELEMETRY = {
    "one_us": "old deployment, one rank-maximum per host at each stage",
    "two_us": "current deployment, same counters",
    "probe_us": "one isolated two-host canary per build, excluding communicator creation",
    "clock": "barrier at every stage boundary, identical stage names on all hosts",
    "repeats": "calls represented by this sample in the client replay",
    "reference": "expected output digest for the entire sample",
}
RUNTIME = {
    "operators": {
        "all_to_all_single": "variable splits copied from NPU to host, no implicit host sync",
        "npu_moe_distribute_dispatch_v2": "MC2 dispatch and combine share the same kwargs",
    },
    "splits": ["async_d2h", "event_wait", "blocking_d2h"],
    "groups": "labels refer to HcclComm handles, resident groups are in use by ordinary collectives",
    "rank_order": "fixed by the model shard assignment on ep",
    "spare_mib": "minimum HBM free per die after model, shared workspace and live communicators",
    "buffer_mib": "configured hccl_buffer_size on every rank, standard symmetric allocator, no overhead",
    "needed_mib": "operator NEEDED_HCCL_BUFFSIZE for this shape",
    "fullmesh_v2": "operator build capability",
}
DASHBOARD = {
    "delta_us": "signed two-node minus one-node contribution by stage, whole traffic window",
    "critical": "stage contributing the largest positive delta, null if none",
    "builds": "one build id per sample in input order, null keeps that sample on current stable EP",
    "projected_us": "shortest correct replay with all selected communicators kept open together",
    "extra_mib": "additional HCCL allocation on each die",
}


def replay(event):
    payload = event["input"]
    result = solve(payload)
    ids = result["builds"]
    if len(ids) != len(payload["traffic"]):
        raise ValueError("missing deployment shape")
    installed = []
    for sample, selected in zip(payload["traffic"], ids):
        opts = {build["id"]: build for build in sample["probes"]}
        installed.append(None if selected is None else opts[selected])
    return {
        "id": event["id"],
        "recommendation": result,
        "canary_configs": installed,
        "recorded_client_window": event["capture"],
    }


if __name__ == "__main__":
    batches = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for event in batches:
        print(json.dumps(replay(event), ensure_ascii=False))
