"""Hybrid model trace replay. python3 service.py [--stdin] accepts a list of recorded batches."""
import json
import sys
from pathlib import Path

from solution import solve

ENGINE = {
    "platform": "Ascend910_9362",
    "runner": "continuous batching, TP1/DP2, external launcher",
    "target": "hybrid causal convolution, GatedDeltaNet, paged attention",
    "proposer": "MTP, greedy",
    "sampler": "sampled_token_ids in sample_order, -1 fills unused columns",
    "input": "packed by request, decode rows start with the pending token followed by proposals",
    "prompt": "a prompt chunk has one post-chunk checkpoint, receives a sample only on the last chunk",
    "state": "one bank per operator, each valid input produces a post-token checkpoint, then graph padding",
    "draft_input": "the draft prefill graph takes a one-position left shift of the current prompt chunk",
    "op": "copy selected checkpoints, set attention cursor, publish tokens, enqueue draft prefill",
    "collective": "coordinate_batch_across_dp on all ranks",
    "format": "CPU integer trace probe, no hardware timing",
}


def logits_probe(conv, ssm, cursor, pending):
    # Read-consumer checksum in the fixed small vocabulary.
    return (19 * conv + 31 * ssm + 7 * cursor + pending) % 251


def replay(row):
    result = solve(row["event"])
    banks = row["snapshots"]
    probes = {}
    for change in result["updates"]:
        key = change["request_id"]
        tokens = change["tokens"]
        probes[key] = {
            "published": tokens,
            "next_id": logits_probe(
                banks["conv"][str(change["conv_read"])],
                banks["ssm"][str(change["ssm_read"])],
                change["cache_length"], tokens[-1] if tokens else 0,
            ),
            "draft_input": change["draft_prefill"],
        }
    return {
        "label": row["label"],
        "live": probes,
        "serial": row["serial"],
        "trace": result,
    }


if __name__ == "__main__":
    records = json.load(sys.stdin) if "--stdin" in sys.argv else json.loads(
        Path(__file__).with_name("traffic.json").read_text()
    )
    for record in records:
        print(json.dumps(replay(record), ensure_ascii=False))
