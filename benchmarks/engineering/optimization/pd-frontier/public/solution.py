def solve(payload):
    profiles = {}
    for item in payload["candidates"]:
        elapsed, tokens = 0, 0
        dies, first, gaps = set(), [], []
        for block in item["blocks"]:
            for req in block["requests"]:
                dies.add(req["die"])
                times = [p[3] for p in req["packets"]]
                if not times:
                    continue
                count = sum(size + draft for _, size, draft, _ in req["packets"])
                first.append(min(times) - req["ready_us"])
                gaps.append((max(times) - min(times)) // count)
                elapsed += max(times) - req["ready_us"]
                tokens += count
        profiles[item["name"]] = {
            "tokens": tokens, "cards": len(dies), "wall_us": elapsed,
            "p95_first_us": max(first, default=0), "p95_tpot_us": [max(gaps, default=0), 1],
            "tps": [tokens * 1_000_000 // max(1, elapsed * len(dies)), 1],
        }
    best = max(profiles, key=lambda name: profiles[name]["tps"][0], default=None)
    return dict(profiles=profiles, selected=best, invalid=[], frontier=[best] if best else [])
