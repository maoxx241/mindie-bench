"""Evaluate prefix agreement, placing draft steps from the upper end of the cache."""

from fractions import Fraction


def solve(payload):
    load, runtime = payload["traffic"], payload["runtime"]
    max_batch = max(len(s["seq_lens"]) for s in load.values())
    best = None
    for option in reversed(payload["profiles"]):
        depth = option["next_n"]
        if depth > min(runtime["draft_cache"], runtime["checkpoints"] - 1):
            continue
        graph = option["graph"]
        if graph is not None:
            if any(len({branch[attr] for branch in graph.values()}) != 2 for attr in ("entry", "pool")):
                continue
            if max_batch > min(graph["target"]["rows"] // (depth + 1), graph["draft"]["rows"]):
                continue
        frames = {}
        cost = Fraction()
        for label, shape in load.items():
            data = option["samples"].get(label)
            if data is None or data["output"] != shape["reference"] or len(data["draft_us"]) != depth:
                break
            lengths = [
                1 + sum(d[:j] == t[:j] for j in range(1, depth + 1))
                for d, t in zip(data["draft_ids"], data["target_ids"])
            ]
            wall = sum([data["post_us"], data["target_us"], *data["draft_us"]])
            cost += Fraction(shape["demand_tokens"], sum(lengths)) * wall
            frames[label] = {
                "token_ids": [target[:n] for n, target in zip(lengths, data["target_ids"])],
                "cycle_us": wall,
                "checkpoint": [count - 1 for count in lengths],
                "seq_lens": [a + b for a, b in zip(shape["seq_lens"], lengths)],
            }
        else:
            if depth == 0:
                base = cost
            if best is None or cost < best[0]:
                best = cost, option["id"], depth, frames
    elapsed, engine, n, frames = best
    limit = runtime["draft_cache"]
    slots = [limit - 1 - i for i in range(n)]
    return dict(
        engine=engine, frames=frames, draft_kv_slots=slots, gain_bps=10000 * base // elapsed - 10000
    )
