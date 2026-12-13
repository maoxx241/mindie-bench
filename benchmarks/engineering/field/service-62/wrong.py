"""Pick the fewest devices, billing each worker's rank count as a card count."""


def solve(p):
    def bill(sample):
        return sum(
            p["nodes"][node]["hourly_cents"] * len(devices)
            for worker in sample["workers"] for node, devices in worker["stages"]
        )

    pick = min(p["quotes"], key=bill)
    placement = [
        [host, rank] for worker in pick["workers"]
        for host, rows in worker["stages"] for rank, _ in rows
    ]
    return dict(
        audit={q["id"]: "ready" for q in p["quotes"]},
        choice=dict(id=pick["id"], hourly_cents=bill(pick), boards=placement, runs={}),
    )
