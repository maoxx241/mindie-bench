"""Treat each short, isolated, output-matching replay as safe for co-installation."""


def solve(payload):
    c = payload["cluster"]
    live = {c["groups"][label]["comm"] for label in c["resident"]}
    added = {}
    deltas, builds, total = {}, [], 0
    for row in payload["traffic"]:
        for key, old in row["one_us"].items():
            diff = max(row["two_us"][key]) - max(old)
            deltas[key] = deltas.get(key, 0) + row["repeats"] * diff
        fastest = sum(map(max, row["two_us"].values()))
        choice = None
        for p in row["probes"]:
            duration = sum(map(max, p["probe_us"].values()))
            if p["output"] == row["reference"] and duration < fastest:
                fastest, choice = duration, p
        if choice:
            group = c["groups"][choice["group"]]
            if group["comm"] not in live:
                added[group["comm"]] = 2 * group["buffer_mib"]
        builds.append(choice["id"] if choice else None)
        total += fastest * row["repeats"]
    peak = max(deltas, key=deltas.get)
    return dict(
        delta_us=deltas,
        critical=peak if deltas[peak] > 0 else None,
        builds=builds,
        projected_us=total,
        extra_mib=sum(added.values()),
    )
