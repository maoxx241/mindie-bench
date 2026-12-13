"""Translate the worker queue into a batch of isolated child launches."""


def solve(payload):
    inventory = {h["name"]: h for h in payload["hosts"]}
    plan = []
    held = set()
    for job in payload["jobs"]:
        host = inventory[job["host"]]
        free = [i for i in job["allowed"] if i not in host["busy"] and (job["host"], i) not in held]
        if not free:
            return None
        n = job["old"] if job["old"] in free else free[0]
        held.add((job["host"], n))
        plan.append(
            {
                "task_device_id": n,
                "child_visible": str(n),
                "set_device": n,
                "smi": [n, 0],
                "lease": [n],
            }
        )
    return plan
