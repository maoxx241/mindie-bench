def solve(payload):
    result = []
    live = {}
    for event in payload["events"]:
        rid = event["id"]
        copies, released = [], []
        if event["op"] == "open":
            live[rid] = event
            for dest in range(payload["d_tp"]):
                source = dest % payload["p_tp"]
                for src, dst in zip(event["src"][source], event["dst"][dest]):
                    copies.append([dest, dst, 0, 0, source, src, 0, 0, payload["p_page"]])
        elif rid in live:
            request = live.pop(rid)
            released = [[r, page] for r, pages in enumerate(request["src"]) for page in pages]
        pending = [[key, req["generation"], list(range(payload["d_tp"]))] for key, req in sorted(live.items())]
        result.append(dict(copies=copies, released=sorted(released), pending=pending))
    return {"frames": result}
