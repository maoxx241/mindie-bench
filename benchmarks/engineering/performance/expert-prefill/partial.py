def solve(payload):
    p = payload
    ranks = range(len(p["pending"]))
    base, waits, joint, chunks = [], [], [], []
    left = p["pending"][:]
    for step in p["steps"]:
        loads = step["base_us"][:]
        send, receive = [0] * len(loads), [0] * len(loads)
        for rank, routes in enumerate(step["routes"]):
            for e, count in enumerate(routes):
                target = p["owners"][e]
                loads[target] += count * p["token_us"][e]
                if rank != target:
                    send[rank] += count
                    receive[target] += count
        wire = [
            p["collective_start_us"] - (-max(x, y) // speed) if x or y else 0
            for x, y, speed in zip(send, receive, p["link_tokens_per_us"])
        ]
        duration = max(loads) + max(wire)
        base.append(duration)
        waits.append([duration - loads[r] - wire[r] for r in ranks])
        row = [0] * len(loads)
        if duration <= p["sla_us"]:
            for _ in range(step["slots"]):
                allowed = []
                for r in ranks:
                    cost = p["block_us"][r] + (0 if row[r] else p["launch_us"][r])
                    if left[r] and loads[r] + cost + max(wire) <= p["sla_us"]:
                        allowed.append((-min(left[r], p["block"]), r, cost))
                if not allowed:
                    break
                volume, r, cost = min(allowed)
                loads[r] += cost
                left[r] += volume
                row[r] -= volume
        joint.append(max(loads) + max(wire))
        chunks.append(row)
    return dict(baseline_us=base, move=None, gain_us=0, decode_us=base, sync_wait_us=waits,
                chunks=chunks, joint_us=joint, remaining=left)
