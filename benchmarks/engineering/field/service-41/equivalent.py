"""Solve each host separately with a branch-and-bound search, allowing different tie breaks."""


def solve(p):
    out = [None] * len(p["jobs"])
    for h in p["hosts"]:
        local = [(i, j) for i, j in enumerate(p["jobs"]) if j["host"] == h["name"]]
        if not local:
            continue
        if h["epoch"] != h["sample_epoch"]:
            return None
        local.sort(key=lambda item: len(item[1]["allowed"]))
        parts = {bus: (a, b, c) for a, b, c, bus in h["smi"]}
        devices = {str(slot): parts[bus] for slot, bus in h["runtime"]}
        order = h["parent_visible"].split(",")
        solution = None
        bound = len(local) + 1

        def place(i, unavailable, cost, assignment):
            nonlocal solution, bound
            if cost >= bound:
                return
            if i == len(local):
                solution, bound = assignment, cost
                return
            idx, job = local[i]
            for x in reversed(job["allowed"]):
                token = order[x]
                npu, chip, die = devices[token]
                need = {die}
                if job["kind"] == "timing":
                    need.update(phy for board, _, phy, _ in h["smi"] if board == npu)
                if need.isdisjoint(unavailable):
                    row = dict(
                        task_device_id=x,
                        child_visible=token,
                        set_device=0,
                        smi=[npu, chip],
                        lease=sorted(need, reverse=True),
                    )
                    moved = int(job["old"] is not None and job["old"] != x)
                    place(i + 1, unavailable | need, cost + moved, assignment + [(idx, row)])

        place(0, set(h["busy"]), 0, [])
        if solution is None:
            return None
        for idx, row in solution:
            out[idx] = row
    return out
