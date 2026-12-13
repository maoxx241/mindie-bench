"""Select a saved launch recipe and render its quote for the fleet broker."""


def solve(payload):
    nodes = payload["nodes"]
    audit, choice = {}, None
    top = -1
    for sample in payload["quotes"]:
        used = {}
        for replica in sample["workers"]:
            for host, devices in replica["stages"]:
                for die, _ in devices:
                    used[host] = die // 2
        price = sum(nodes[h]["hourly_cents"] for h in used)
        scores = {}
        for tag, run in sample["runs"].items():
            requests = sum(r[1] for r in run["rows"])
            tokens = sum(r[1] * r[2] for r in run["rows"])
            scores[tag] = [requests, tokens, run["wall_ms"]]
        audit[sample["id"]] = "ready"
        throughput = sum(t / ms for _, t, ms in scores.values())
        if throughput > top:
            top = throughput
            choice = {
                "id": sample["id"],
                "boards": [[host, card] for host, card in used.items()],
                "hourly_cents": price,
                "runs": scores,
            }
    return {"audit": audit, "choice": choice}
