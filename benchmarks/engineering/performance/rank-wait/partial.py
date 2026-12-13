from collections import defaultdict


def measure(intervals):
    boundary = defaultdict(int)
    for a, b in intervals:
        if a < b:
            boundary[a] += 1
            boundary[b] -= 1
    count = total = last = 0
    for t in sorted(boundary):
        if count:
            total += t - last
        count += boundary[t]
        last = t
    return total


def solve(payload):
    lo, hi = payload["window"]
    ready = {}
    for card in payload["ranks"]:
        for _, begin, _, *event in card["events"]:
            if event:
                key = tuple(event)
                start = begin + card["offset_ns"]
                ready[key] = max(ready.get(key, start), start)
    rows = {}
    for card in payload["ranks"]:
        work, comm, transfer = [], [], []
        for _, begin, finish, *event in card["events"]:
            a, b = max(lo, begin + card["offset_ns"]), min(hi, finish + card["offset_ns"])
            if event:
                comm.append((a, b))
                transfer.append((max(a, ready[tuple(event)]), b))
            else:
                work.append((a, b))
        resources = defaultdict(list)
        for space, address, length in card["regions"]:
            resources[space].append((address, address + length))
        hbm = sum(measure(intervals) for intervals in resources.values())
        busy, active = measure(work + comm), measure(work + transfer)
        compute, traffic = measure(work), measure(comm)
        rows[card["id"]] = dict(
            compute_ns=compute, comm_ns=traffic, overlap_ns=compute + traffic - busy,
            exposed_comm_ns=busy - compute, busy_ns=busy, active_ns=active, unknown_ns=0,
            wait_ns=busy - active, accounted_bytes=hbm, untracked_bytes=max(0, card["used_bytes"] - hbm),
            overreported_bytes=max(0, hbm - card["used_bytes"]),
        )
    worst = max(row["active_ns"] for row in rows.values())
    leaders = sorted(r for r, row in rows.items() if worst and row["active_ns"] == worst)
    return dict(by_rank=rows, candidates=leaders, straggler=leaders[0] if len(leaders) == 1 else None)
