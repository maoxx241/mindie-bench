def solve(payload):
    lo, hi = payload["window"]
    rows = {}
    for card in payload["ranks"]:
        total = {"compute": 0, "collective": 0}
        for kind, start, end, *_ in card["events"]:
            total[kind] += max(0, min(hi, end) - max(lo, start))
        compute, comm = total.values()
        size = sum(record[2] for record in card["regions"])
        rows[card["id"]] = {
            "compute_ns": compute, "comm_ns": comm, "overlap_ns": 0,
            "exposed_comm_ns": comm, "busy_ns": compute + comm,
            "active_ns": compute + comm, "unknown_ns": 0, "wait_ns": 0,
            "accounted_bytes": size, "untracked_bytes": max(0, card["used_bytes"] - size),
            "overreported_bytes": 0,
        }
    worst = max(rows, key=lambda rid: rows[rid]["comm_ns"])
    return {"by_rank": rows, "candidates": [worst], "straggler": worst}
