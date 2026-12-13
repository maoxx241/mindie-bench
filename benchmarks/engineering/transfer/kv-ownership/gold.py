from collections import defaultdict


def _layout(heads, tp):
    rows = []
    for rank in range(tp):
        if tp > heads:
            rows.append([rank // (tp // heads)])
        else:
            rows.append(list(range(rank * heads // tp, (rank + 1) * heads // tp)))
    return rows


def _reserve(p, event):
    providers = defaultdict(list)
    for rank, heads in enumerate(_layout(p["heads"], p["p_tp"])):
        for local, head in enumerate(heads):
            providers[head].append((rank, local))
    index = defaultdict(int)
    reads = defaultdict(set)
    copies = []
    for dest, heads in enumerate(_layout(p["heads"], p["d_tp"])):
        for local, head in enumerate(heads):
            pool = providers[head]
            src, lane = pool[(event["rotation"] + index[head]) % len(pool)]
            index[head] += 1
            pos = event["cached"]
            while pos < event["tokens"]:
                a, x = divmod(pos, p["p_page"])
                b, y = divmod(pos, p["d_page"])
                size = min(event["tokens"] - pos, p["p_page"] - x, p["d_page"] - y)
                page = event["src"][src][a]
                reads[dest].add((src, page))
                copies.append([dest, event["dst"][dest][b], y, local, src, page, x, lane, size])
                pos += size
    return copies, reads


def solve(payload):
    live, highest, held, frames = {}, {}, set(), []
    for event in payload["events"]:
        name, gen, op = event["id"], event["generation"], event["op"]
        copies = []
        if op == "open" and gen > highest.get(name, 0):
            highest[name] = gen
            valid = -(-event["tokens"] // payload["p_page"])
            held.update((r, page) for r, pages in enumerate(event["src"]) for page in pages[:valid])
            copies, dependencies = _reserve(payload, event)
            live[name] = dependencies
        elif name in live and gen == highest[name]:
            if op == "ack":
                live[name].pop(event["rank"], None)
            elif op in {"cancel", "timeout"}:
                del live[name]
        if not live.get(name):
            live.pop(name, None)
        needed = {page for request in live.values() for pages in request.values() for page in pages}
        released = [list(page) for page in sorted(held - needed)]
        held = needed
        pending = [[rid, highest[rid], sorted(live[rid])] for rid in sorted(live)]
        frames.append(dict(copies=copies, released=released, pending=pending))
    return dict(frames=frames)
