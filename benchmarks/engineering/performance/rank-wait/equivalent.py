def measure(spans):
    end = None
    result = 0
    for a, b in sorted(spans):
        if a < b:
            result += b - a if end is None else max(0, b - max(end, a))
            end = b if end is None else max(b, end)
    return result


def solve(payload):
    lo, hi = payload["window"]
    reach = {}
    for rank in payload["ranks"]:
        for _, t, _, *key in rank["events"]:
            if key:
                reach.setdefault(tuple(key), set()).add((rank["id"], t + rank["offset_ns"]))
    out = {}
    for rank in payload["ranks"]:
        kernel, network, transport, uncertain = [], [], [], []
        for _, begin, finish, *key in rank["events"]:
            start = max(begin + rank["offset_ns"], lo)
            end = min(finish + rank["offset_ns"], hi)
            if not key:
                kernel.append((start, end))
                continue
            network.append((start, end))
            group = reach[tuple(key)]
            if len(group) != len(payload["groups"][key[0]]):
                uncertain.append((start, end))
            else:
                ready = max(t for _, t in group)
                transport.append((max(start, ready), end))
        work = kernel + transport
        active = measure(work)
        upper = measure(work + uncertain)
        busy = measure(kernel + network)
        hbm = {}
        for arena, begin, size in rank["regions"]:
            hbm.setdefault(arena, []).append((begin, begin + size))
        counted = sum(measure(group) for group in hbm.values())
        compute, comm = measure(kernel), measure(network)
        out[rank["id"]] = dict(
            compute_ns=compute, comm_ns=comm, busy_ns=busy, active_ns=active,
            overlap_ns=compute + comm - busy, exposed_comm_ns=busy - compute,
            unknown_ns=upper - active, wait_ns=busy - upper, accounted_bytes=counted,
            untracked_bytes=max(0, rank["used_bytes"] - counted),
            overreported_bytes=max(0, counted - rank["used_bytes"]),
        )
    possible = []
    for rid, stats in out.items():
        cap = stats["busy_ns"] - stats["wait_ns"]
        if cap and all(other["active_ns"] <= cap for other in out.values()):
            possible.append(rid)
    return dict(by_rank=out, candidates=sorted(possible),
                straggler=possible[0] if len(possible) == 1 else None)
