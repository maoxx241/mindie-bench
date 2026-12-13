def solve(payload):
    start, stop = payload["window"]
    rows = {}
    for rank in payload["ranks"]:
        def total(kind):
            return sum(max(0, min(stop, b) - max(start, a)) for k, a, b, *_ in rank["events"] if k == kind)

        work, traffic = total("compute"), total("collective")
        charged = sum(size for _, _, size in rank["regions"])
        rows[rank["id"]] = dict(
            compute_ns=work, comm_ns=traffic, busy_ns=work + traffic, active_ns=work,
            overlap_ns=0, exposed_comm_ns=traffic, wait_ns=traffic, unknown_ns=0,
            accounted_bytes=charged, untracked_bytes=max(rank["used_bytes"] - charged, 0),
            overreported_bytes=max(charged - rank["used_bytes"], 0),
        )
    longest = max(row["active_ns"] for row in rows.values())
    candidates = sorted(r for r, row in rows.items() if longest and row["active_ns"] == longest)
    return dict(by_rank=rows, candidates=candidates, straggler=candidates[0] if len(candidates) == 1 else None)
