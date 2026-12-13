"""A3 worker scheduler. Replay a traffic window, or read a JSON batch with --stdin."""

import json
import sys
from pathlib import Path

from solution import solve

# All jobs in the transaction overlap and run independent experiments.
CONTRACT = {
    "runtime": ["unmasked ACL device token in this container", "Bus-Id"],
    "smi": ["NPU ID", "Chip ID", "Phy-ID", "Bus-Id"],
    "busy": "host Phy-ID leases from other processes",
    "parent_visible": "parent ASCEND_RT_VISIBLE_DEVICES",
    "allowed": "parent task device indices permitted by the caller",
    "old": "previous task device index, null for a new worker",
    "inventory": "sample_epoch must match host epoch at dispatch",
    "worker": "one visible device, clean child environment",
    "lease_scope": {"timing": "exclusive physical card", "check": "exclusive die"},
    "admission": "all jobs or defer transaction",
    "objective": "fewest existing workers rebound",
}


def spawn(job, pick):
    return {
        "host": job["host"],
        "worker_device": pick["task_device_id"],
        "env": {"ASCEND_RT_VISIBLE_DEVICES": pick["child_visible"]},
        "torch.npu.set_device": pick["set_device"],
        "monitor": ["npu-smi", "info", "-i", pick["smi"][0], "-c", pick["smi"][1]],
        "reserve_phy_ids": pick["lease"],
    }


def replay(event):
    batch = event["input"]
    plan = solve(batch)
    launch = None
    if plan is not None:
        if len(plan) != len(batch["jobs"]):
            raise ValueError("transaction length mismatch")
        pairs = list(zip(batch["jobs"], plan))
        launch = {
            "workers": [spawn(*pair) for pair in pairs],
            "rebindings": sum(j["old"] not in (None, p["task_device_id"]) for j, p in pairs),
        }
    return {
        "id": event["id"],
        "current_launch": launch,
        "recorded_device_trace": event.get("capture"),
    }


if __name__ == "__main__":
    batches = (
        json.load(sys.stdin)
        if "--stdin" in sys.argv
        else json.loads(Path(__file__).with_name("traffic.json").read_text(encoding="utf-8"))
    )
    for event in batches:
        print(json.dumps(replay(event), ensure_ascii=False))
