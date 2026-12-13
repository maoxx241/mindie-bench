def solve(payload):
    points = []
    for pool in payload["pools"]:
        best = max(pool["points"], key=lambda x: sum(row["tokens"] for row in x["runs"]))
        points.append((pool["name"], best))
    cost = sum(cfg["prepare_s"] + sum(payload["build_s"][k] for k in cfg["builds"]) for _, cfg in points)
    if cost > payload["budget_s"]:
        return dict(plan=None, feasible=0, best_count=0)
    chosen = [[name, cfg["name"]] for name, cfg in points]
    totals = [sum(cfg["runs"][i]["tokens"] for _, cfg in points) for i in range(len(payload["loads"]))]
    baseline = sum(row["baseline_tokens"] for row in payload["loads"])
    plan = dict(choices=chosen, tokens=totals, ratio=[sum(totals), baseline], limiting=[],
                cost_s=cost, peaks=[[0, 0, 0] for _ in payload["links"]])
    return dict(plan=plan, feasible=1, best_count=1)
