"""Layer output replay. python3 service.py [--stdin] reads a list of records."""

import json
import math
import sys
from pathlib import Path

from solution import solve

MODEL = {
    "backend": "vLLM-Ascend FlashAttn, grouped-query attention",
    "probe": "scaled-down CPU tensors, frozen Q/K/V, serial dense reference",
    "q": "TND, packed requests",
    "cache": "PA_BBND [page,slot,head,channel] or PA_BNBD [page,head,slot,channel]",
    "batch": "each replay supplies the scheduler and device views of one step",
    "output": "one TND array per call, real query rows in input order, absolute tolerance 1e-5",
}


def replay(record):
    output = solve(record["input"])
    reference = record["serial"]

    def error(x, y):
        if isinstance(y, list):
            return max(error(u, v) for u, v in zip(x, y, strict=True))
        if type(x) not in (float, int) or not math.isfinite(x):
            raise ValueError("invalid output")
        return abs(x - y)

    return {
        "id": record["id"],
        "max_abs": [error(x, y) for x, y in zip(output, reference, strict=True)],
        "live": output,
        "serial": reference,
    }


if __name__ == "__main__":
    records = json.load(sys.stdin) if "--stdin" in sys.argv else json.loads(
        Path(__file__).with_name("traffic.json").read_bytes()
    )
    for row in records:
        print(json.dumps(replay(row), allow_nan=False))
