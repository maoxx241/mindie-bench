from heapq import heappop, heappush


def _profile(p, owners, copy):
    rows = []
    for step in p["steps"]:
        loads = step["base_us"][:]
        send = [0] * len(loads)
        receive = send.copy()
        for source, counts in enumerate(step["routes"]):
            for e, n in enumerate(counts):
                dest = owners[e]
                loads[dest] += p["token_us"][e] * n
                if dest != source:
                    send[source] += n
                    receive[dest] += n
        links = []
        for x, y, speed in zip(send, receive, p["link_tokens_per_us"]):
            n = max(x, y)
            links.append(p["collective_start_us"] + (n + speed - 1) // speed if n else 0)
        time = max(loads) + max(links)
        waits = [time - c - net for c, net in zip(loads, links)]
        rows.append((time + copy, loads, waits))
        copy = 0
    return rows


def solve(payload):
    p = payload
    owners = p["owners"]
    selected = _profile(p, owners, 0)
    original = [t for t, _, _ in selected]
    total = [sum(column) for column in zip(*(c for _, c, _ in selected))]
    best = None
    if 10000 * len(total) * max(total) > p["trigger_bp"] * sum(total):
        for expert, dest, cost in p["moves"]:
            if owners.count(dest) >= p["expert_limits"][dest]:
                continue
            layout = owners[:]
            layout[expert] = dest
            candidate = _profile(p, layout, cost)
            times = [t for t, _, _ in candidate]
            gain = sum(original) - sum(times)
            if gain <= p["min_gain_us"] or any(t > max(p["sla_us"], b) for t, b in zip(times, original)):
                continue
            key = (-gain, max(times), expert, dest)
            if best is None or key < best:
                best, selected = key, candidate

    pending = p["pending"][:]
    block = p["block"]
    chunks, joint = [], []
    for (time, loads, _), step in zip(selected, p["steps"]):
        fixed = time - max(loads)
        budget = []
        choices = []
        for r, load in enumerate(loads):
            slack = p["sla_us"] - fixed - load - p["launch_us"][r]
            budget.append(slack // p["block_us"][r])
            if time <= p["sla_us"] and budget[r] > 0 and pending[r]:
                heappush(choices, (-min(block, pending[r]), r))
        row = [0] * len(loads)
        for _ in range(step["slots"]):
            if not choices:
                break
            negative, r = heappop(choices)
            pending[r] += negative
            row[r] -= negative
            budget[r] -= 1
            if pending[r] and budget[r]:
                heappush(choices, (-min(block, pending[r]), r))
        extended = loads[:]
        for r, tokens in enumerate(row):
            if tokens:
                extended[r] += p["launch_us"][r] + (tokens + block - 1) // block * p["block_us"][r]
        chunks.append(row)
        joint.append(max(extended) + fixed)
    return dict(
        baseline_us=original, move=list(best[2:]) if best else None,
        gain_us=-best[0] if best else 0, decode_us=[t for t, _, _ in selected],
        sync_wait_us=[w for _, _, w in selected], chunks=chunks, joint_us=joint, remaining=pending,
    )
