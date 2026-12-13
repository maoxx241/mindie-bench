"""Assume the runtime token is a consecutive flat die number on every host."""


def solve(p):
    visible = {h["name"]: h["parent_visible"].split(",") for h in p["hosts"]}
    plan = []
    for job in p["jobs"]:
        n = job["allowed"][0]
        token = visible[job["host"]][n]
        flat = int(token)
        plan.append(
            dict(
                task_device_id=n,
                child_visible=token,
                set_device=0,
                smi=[flat // 2, flat % 2],
                lease=[flat],
            )
        )
    return plan
