"""Dynamic programming over candidate slots and host-scoped die leases."""

from functools import lru_cache


def solve(payload):
    mapping, packages, busy = {}, {}, set()
    for h in payload["hosts"]:
        host = h["name"]
        if h["epoch"] != h["sample_epoch"]:
            continue
        inventory = {}
        for card, chip, phy, bus in h["smi"]:
            packages.setdefault((host, card), []).append(phy)
            inventory[bus] = card, chip, phy
        buses = dict(h["runtime"])
        for n, t in enumerate(h["parent_visible"].split(",")):
            mapping[host, n] = (t, *inventory[buses[int(t)]])
        busy.update((host, phy) for phy in h["busy"])
    jobs = payload["jobs"]

    @lru_cache(None)
    def search(i, taken):
        if i == len(jobs):
            return 0, []
        job = jobs[i]
        host = job["host"]
        best = None
        for n in job["allowed"]:
            if (host, n) not in mapping:
                continue
            tok, card, chip, phy = mapping[host, n]
            lease = packages[host, card] if job["kind"] == "timing" else [phy]
            claims = frozenset((host, member) for member in lease)
            if taken & claims:
                continue
            rest = search(i + 1, taken | claims)
            if rest is None:
                continue
            cost = rest[0] + int(job["old"] not in (None, n))
            plan = dict(task_device_id=n, child_visible=tok, set_device=0, smi=[card, chip], lease=lease)
            if best is None or cost < best[0]:
                best = cost, [plan] + rest[1]
        return best

    found = search(0, frozenset(busy))
    return found[1] if found else None
