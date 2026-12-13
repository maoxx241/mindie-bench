"""Assume the same workload necessarily halves in cost when the rank count doubles."""


def solve(payload):
    original = {}
    rows = payload["traffic"]
    for row in rows:
        for key, timings in row["one_us"].items():
            original[key] = original.get(key, 0) + row["repeats"] * sum(timings)
    return dict(
        delta_us={k: -(v // 2) for k, v in original.items()},
        critical=None,
        builds=[None] * len(rows),
        projected_us=sum(original.values()) // 2,
        extra_mib=0,
    )
