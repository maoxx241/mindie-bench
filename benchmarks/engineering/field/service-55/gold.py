"""Solve by retaining the cheapest prefix for each set of open communication handles."""


def solve(payload):
    cluster = payload["cluster"]
    groups = cluster["groups"]
    members = groups["ep"]["rank_order"]
    resident = {groups[name]["comm"] for name in cluster["resident"]}
    capacities = {v["comm"]: v["buffer_mib"] for v in groups.values()}

    def activate(live, row, p):
        current = dict(live)
        g = groups[p["group"]]
        key = g["comm"]
        if (
            row["reference"] != p["output"]
            or p["needed_mib"] > g["buffer_mib"]
            or members != g["rank_order"]
        ):
            return None
        fused = p["op"] == "npu_moe_distribute_dispatch_v2"
        if fused:
            zero = cluster["zero_experts"]
            if p["copy_expert_num"] != zero or key in resident:
                return None
            if p["comm_alg"] == "fullmesh_v2" and (zero or not cluster["fullmesh_v2"]):
                return None
            if cluster["soc"] == "A2" and cluster["routed_experts"] // len(members) > 24:
                return None
        elif p["splits"] not in ("blocking_d2h", "event_wait"):
            return None
        if current.get(key, fused) != fused:
            return None
        if key not in resident:
            current[key] = fused
        return frozenset(current.items())

    def extra(live):
        return sum(2 * capacities[k] for k, _ in live)

    deltas = {}
    frontier = {frozenset(): (0, [])}
    for row in payload["traffic"]:
        freq = row["repeats"]
        for stage, old in row["one_us"].items():
            diff = max(row["two_us"][stage]) - max(old)
            deltas[stage] = deltas.get(stage, 0) + diff * freq
        after = {}
        for live, (cost, ids) in frontier.items():
            for p in [None] + row["probes"]:
                opened = live if p is None else activate(live, row, p)
                if opened is None or extra(opened) > cluster["spare_mib"]:
                    continue
                clock = row["two_us"] if p is None else p["probe_us"]
                total = cost + freq * sum(max(v) for v in clock.values())
                if opened not in after or after[opened][0] > total:
                    after[opened] = total, ids + [p["id"] if p else None]
        frontier = after
    winner = min(frontier, key=lambda k: frontier[k][0])
    us, ids = frontier[winner]
    worst = max(deltas, key=deltas.get)
    return dict(
        delta_us=deltas,
        critical=worst if deltas[worst] > 0 else None,
        projected_us=us,
        builds=ids,
        extra_mib=extra(winner),
    )
