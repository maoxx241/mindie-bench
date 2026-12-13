from fractions import Fraction


def solve(payload):
    p = payload
    ranks = range(len(p["pending"]))
    experts = range(len(p["owners"]))
    steps = p["steps"]
    work = [[sum(source[e] for source in step["routes"]) for e in experts] for step in steps]

    def schedule(place, fee):
        times, waits, compute = [], [], []
        for step, counts in zip(steps, work):
            local = [sum(step["routes"][r][e] for e in experts if place[e] == r) for r in ranks]
            load, transfer = [], []
            for r in ranks:
                use = [e for e in experts if place[e] == r]
                load.append(step["base_us"][r] + sum(counts[e] * p["token_us"][e] for e in use))
                traffic = max(sum(counts[e] for e in use), sum(step["routes"][r])) - local[r]
                duration = -(-traffic // p["link_tokens_per_us"][r])
                transfer.append(duration + (p["collective_start_us"] if traffic else 0))
            compute.append(load)
            times.append(max(load) + max(transfer))
            waits.append([max(load) - load[r] + max(transfer) - transfer[r] for r in ranks])
        times[0] += fee
        return times, waits, compute

    baseline = schedule(p["owners"], 0)
    original = baseline[0]
    loads = [sum(col) for col in zip(*baseline[2])]
    plans = {}
    if sum(loads) and Fraction(max(loads) * len(ranks), sum(loads)) > Fraction(p["trigger_bp"], 10000):
        for e, dst, cost in p["moves"]:
            placement = [dst if k == e else r for k, r in enumerate(p["owners"])]
            if any(placement.count(r) > p["expert_limits"][r] for r in ranks):
                continue
            change = schedule(placement, cost)
            trial = change[0]
            if sum(trial) + p["min_gain_us"] >= sum(original):
                continue
            if all(new <= p["sla_us"] or new <= old for new, old in zip(trial, original)):
                plans[sum(trial), max(trial), e, dst] = change
    key = min(plans, default=None)
    times, waits, loads = plans.get(key, baseline)

    left = p["pending"][:]
    size = p["block"]
    chunks, joint = [], []
    for step, elapsed, load in zip(steps, times, loads):
        spare = p["sla_us"] - elapsed
        allocation = [0] * len(ranks)
        slots = step["slots"]
        tails = []
        if spare >= 0:
            for r in ranks:
                available = spare + max(load) - load[r] - p["launch_us"][r]
                allowed = max(0, available // p["block_us"][r])
                full, tail = divmod(left[r], size)
                take = min(slots, allowed, full)
                slots -= take
                allocation[r] = size * take
                if allowed > full and tail:
                    tails.append((-tail, r))
            for tail, r in sorted(tails)[:slots]:
                allocation[r] -= tail
        updated = []
        for r in ranks:
            left[r] -= allocation[r]
            blocks = -(-allocation[r] // size)
            extra = blocks * p["block_us"][r] + p["launch_us"][r] if blocks else 0
            updated.append(load[r] + extra)
        chunks.append(allocation)
        joint.append(elapsed + max(updated) - max(load))
    return dict(
        baseline_us=original, move=list(key[2:]) if key else None, gain_us=sum(original) - sum(times),
        decode_us=times, sync_wait_us=waits, chunks=chunks, joint_us=joint, remaining=left,
    )
