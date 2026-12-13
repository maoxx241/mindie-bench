def solve(payload):
    frames, requests = [], {}
    p, d = payload["p_page"], payload["d_page"]
    for e in payload["events"]:
        key = e["id"]
        released, copies = [], []
        if e["op"] == "open":
            requests[key] = (e, set(range(payload["d_tp"])))
            for dest in range(payload["d_tp"]):
                source = dest % payload["p_tp"]
                start = e["cached"]
                while start < e["tokens"]:
                    i, x = divmod(start, p)
                    j, y = divmod(start, d)
                    count = min(p - x, d - y, e["tokens"] - start)
                    copies.append([dest, e["dst"][dest][j], y, 0, source, e["src"][source][i], x, 0, count])
                    start += count
        elif key in requests:
            request, pending = requests[key]
            if e["op"] == "ack":
                pending.discard(e["rank"])
            else:
                pending.clear()
            if not pending:
                released = [[r, page] for r, pages in enumerate(request["src"]) for page in pages]
                del requests[key]
        active = [[rid, info["generation"], sorted(ranks)]
                  for rid, (info, ranks) in sorted(requests.items())]
        frames.append(dict(copies=copies, released=sorted(released), pending=active))
    return dict(frames=frames)
