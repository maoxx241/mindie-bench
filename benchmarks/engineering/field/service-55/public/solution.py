"""Scale-out dashboard and MoE dispatcher selection."""

from collections import Counter


def _profile(trace):
    return {stage: sum(times) // len(times) for stage, times in trace.items()}


def solve(payload):
    changes, builds = Counter(), []
    projected = 0
    opened = set()
    for sample in payload["traffic"]:
        repeat = sample["repeats"]
        old, current = _profile(sample["one_us"]), _profile(sample["two_us"])
        for stage in old:
            changes[stage] += repeat * (current[stage] - old[stage])
        options = [(sum(current.values()), None)]
        for probe in sample["probes"]:
            if probe["output"] == sample["reference"]:
                options.append((sum(_profile(probe["probe_us"]).values()), probe))
        elapsed, item = min(options, key=lambda candidate: candidate[0])
        projected += repeat * elapsed
        builds.append(item["id"] if item else None)
        if item:
            opened.add(item["group"])
    slowest = max(changes, key=changes.get)
    cluster = payload["cluster"]
    extra = sum(cluster["groups"][g]["buffer_mib"] for g in opened.difference(cluster["resident"]))
    return {
        "delta_us": dict(changes),
        "critical": slowest if changes[slowest] > 0 else None,
        "builds": builds,
        "projected_us": projected,
        "extra_mib": extra,
    }
