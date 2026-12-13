"""Backtrack from the last shape and assign the communicator owner at first use."""


def solve(payload):
    c, rows = payload["cluster"], payload["traffic"]
    directory = c["groups"]
    occupied = {directory[n]["comm"]: "shared" for n in c["resident"]}
    baseline = directory["ep"]["rank_order"]
    stats = {}
    for row in reversed(rows):
        for k, times in row["two_us"].items():
            stats[k] = stats.get(k, 0) + (max(times) - max(row["one_us"][k])) * row["repeats"]
    best = None

    def search(i, left, owners, latency, suffix):
        nonlocal best
        if left < 0 or (best and latency >= best[0]):
            return
        if i < 0:
            best = latency, suffix, c["spare_mib"] - left
            return
        row = rows[i]
        for option in row["probes"]:
            group = directory[option["group"]]
            pair = group["comm"]
            if group["rank_order"] != baseline or group["buffer_mib"] < option["needed_mib"]:
                continue
            if row["reference"] != option["output"]:
                continue
            if option["op"] == "all_to_all_single":
                owner = "shared"
                if option["splits"] == "async_d2h":
                    continue
            else:
                owner = "mc2"
                if c["soc"] == "A2" and c["routed_experts"] > len(baseline) * 24:
                    continue
                if option["copy_expert_num"] != c["zero_experts"]:
                    continue
                mesh = c["fullmesh_v2"] and c["zero_experts"] == 0
                if option["comm_alg"] != "default" and not mesh:
                    continue
            if pair in owners and owners[pair] != owner:
                continue
            free = left if pair in owners else left - group["buffer_mib"] * 2
            step = sum(map(max, option["probe_us"].values()))
            search(
                i - 1,
                free,
                {**owners, pair: owner},
                latency + row["repeats"] * step,
                [option["id"]] + suffix,
            )
        cost = row["repeats"] * sum(map(max, row["two_us"].values()))
        search(i - 1, left, owners, latency + cost, [None] + suffix)

    search(len(rows) - 1, c["spare_mib"], occupied, 0, [])
    stage = max(stats, key=stats.get)
    return dict(
        delta_us=stats,
        critical=stage if stats[stage] > 0 else None,
        builds=best[1],
        projected_us=best[0],
        extra_mib=best[2],
    )
