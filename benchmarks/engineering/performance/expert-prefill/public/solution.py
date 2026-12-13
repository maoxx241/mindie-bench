def solve(payload):
    owners = payload["owners"].copy()
    pending = payload["pending"].copy()
    times, waits, chunks, joint = [], [], [], []
    for step in payload["steps"]:
        loads = step["base_us"].copy()
        for routes in step["routes"]:
            for expert, count in enumerate(routes):
                loads[owners[expert]] += count * payload["token_us"][expert]
        duration = sum(loads) // len(loads)
        times.append(duration)
        waits.append([max(0, duration - load) for load in loads])
        slots = step["slots"]
        row = []
        for r, amount in enumerate(pending):
            quota = max(0, payload["sla_us"] - duration) // payload["block_us"][r]
            count = min(quota, slots, amount // payload["block"])
            slots -= count
            row.append(count * payload["block"])
            pending[r] -= row[-1]
        chunks.append(row)
        joint.append(duration + max(n // payload["block"] * t for n, t in zip(row, payload["block_us"])))
    return dict(baseline_us=times, move=None, gain_us=0, decode_us=times,
                sync_wait_us=waits, chunks=chunks, joint_us=joint, remaining=pending)
