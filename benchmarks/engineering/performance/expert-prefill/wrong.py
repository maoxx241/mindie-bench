def solve(payload):
    p = payload
    r = len(p["pending"])
    baseline, waits, chunks = [], [], []
    left = p["pending"].copy()
    for step in p["steps"]:
        matrix = [[0] * r for _ in range(r)]
        load = step["base_us"][:]
        for src, counts in enumerate(step["routes"]):
            for e, tokens in enumerate(counts):
                dst = p["owners"][e]
                load[dst] += tokens * p["token_us"][e]
                if src != dst:
                    matrix[src][dst] += tokens
        for rank, col in enumerate(zip(*matrix)):
            volume = max(sum(col), sum(matrix[rank]))
            if volume:
                load[rank] += p["collective_start_us"] - (-volume // p["link_tokens_per_us"][rank])
        baseline.append(max(load))
        waits.append([max(load) - t for t in load])
        scores = [0] * r
        for _ in range(step["slots"]):
            rank = max(range(r), key=left.__getitem__)
            take = min(left[rank], p["block"])
            scores[rank] += take
            left[rank] -= take
        chunks.append(scores)
    return dict(baseline_us=baseline, move=None, gain_us=0, decode_us=baseline,
                sync_wait_us=waits, chunks=chunks, joint_us=baseline, remaining=left)
