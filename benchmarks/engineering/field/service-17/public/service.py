"""A3 vector pipeline. Replay the recorded window or pipe in a JSON batch with --stdin."""

import json
import sys
from pathlib import Path

from solution import solve

# Signatures of the installed ND kernels. All base pointers are aligned.
ABI = {
    "DataCopy": "DataCopy(dst, src, DataCopyParams)",
    "DataCopyPad": {
        "load": "DataCopyPad(local, gm, DataCopyExtParams, DataCopyPadExtParams<T>{false,0,0,0})",
        "store": "DataCopyPad(gm, local, DataCopyExtParams)",
    },
}


def cpu_view(frame):
    row_bytes = frame["element_bytes"] * frame["cols"]
    return {
        name: [[i * frame[name], i * frame[name] + row_bytes] for i in range(frame["rows"])]
        for name in ("x_pitch", "ub_pitch", "y_pitch")
    }


def submit(frame):
    plan = solve(frame)
    # A recorded descriptor may be reused independently at either call site.
    bank = frame["records"]
    launch = {}
    for side in ("load", "store"):
        rec = plan[side]
        api = ABI[rec["api"]]
        registers = [frame["rows"], rec["blockLen"], rec["srcStride"], rec["dstStride"]]
        launch[side] = {
            "symbol": api if isinstance(api, str) else api[side],
            "registers": registers,
            "cache_entries": sorted(plan[side + "_ok"]),
            "compatible": [bank[i] for i in plan[side + "_ok"]],
        }
    return launch


def replay(event):
    frame = event["input"]
    # The identity kernel reads and writes the same local byte ranges on distinct buffers.
    return {
        "id": event["id"],
        "current_launch": submit(frame),
        "cpu_live_bytes": cpu_view(frame),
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
