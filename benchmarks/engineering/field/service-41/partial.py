"""Correct local device translation, but no sibling reservation for timing work."""

from itertools import product


def solve(p):
    hosts = {h["name"]: h for h in p["hosts"]}
    jobs = p["jobs"]
    placements = product(*(j["allowed"] for j in jobs))
    for slots in sorted(
        placements, key=lambda ids: sum(j["old"] not in (None, s) for j, s in zip(jobs, ids))
    ):
        used, result = set(), []
        for task, slot in zip(jobs, slots):
            h = hosts[task["host"]]
            tok = h["parent_visible"].split(",")[slot]
            addr = dict(h["runtime"])[int(tok)]
            n, c, phy, _ = next(x for x in h["smi"] if x[3] == addr)
            key = h["name"], phy
            if h["epoch"] != h["sample_epoch"] or phy in h["busy"] or key in used:
                break
            used.add(key)
            result.append(
                dict(task_device_id=slot, child_visible=tok, set_device=0, smi=[n, c], lease=[phy])
            )
        else:
            return result
    return None
