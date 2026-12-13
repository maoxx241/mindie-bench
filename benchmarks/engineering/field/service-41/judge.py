"""Independent check by enumerating feasible sets of physical package and die claims."""

from itertools import product
from random import Random


def _host(rng, name, count):
    total = 2 * count
    addresses = [f"0000:{i:02x}:00.0" for i in rng.sample(range(32, 222), total)]
    physical = rng.sample(range(total), total)
    cards = rng.sample(range(8), count)
    smi = [[cards[i // 2], i % 2, physical[i], address] for i, address in enumerate(addresses)]
    devices = rng.sample(range(total), total)
    runtime = [list(row) for row in zip(devices, addresses)]
    rng.shuffle(runtime)
    rng.shuffle(smi)
    visible = rng.sample(devices, rng.randint(max(2, total - 3), total))
    epoch = rng.randint(1, 100000)
    return dict(
        name=name,
        epoch=epoch,
        sample_epoch=epoch,
        smi=smi,
        runtime=runtime,
        parent_visible=",".join(map(str, visible)),
        busy=[],
    )


def _job(host, kind, allowed, old=None):
    return dict(host=host, kind=kind, allowed=allowed, old=old)


def _trace(seed):
    rng = Random(seed)
    nodes = [_host(rng, key, rng.randint(3, 6)) for key in ("a", "b", "c")[: rng.randint(1, 3)]]
    jobs = []
    for host in nodes:
        names = list(range(len(host["parent_visible"].split(","))))
        for _ in range(rng.randint(1, 3)):
            choices = rng.sample(names, rng.randint(1, min(len(names), 4)))
            prior = rng.choice([None, *choices, rng.choice(names)])
            jobs.append(_job(host["name"], rng.choice(["check", "timing"]), choices, prior))
        if rng.choice((True, False)):
            host["busy"].append(rng.choice(host["smi"])[2])
    if rng.randrange(12) == 0:
        rng.choice(nodes)["sample_epoch"] -= 1
    rng.shuffle(jobs)
    return dict(hosts=nodes, jobs=jobs[:7])


def cases():
    def node(name, busy=(), stale=False):
        return dict(
            name=name,
            epoch=4,
            sample_epoch=3 if stale else 4,
            busy=list(busy),
            parent_visible="1,2,0",
            runtime=[[2, "0000:ae:00.0"], [0, "0000:b2:00.0"], [1, "0000:a9:00.0"]],
            smi=[
                [3, 1, 2, "0000:a9:00.0"],
                [1, 0, 0, "0000:ae:00.0"],
                [1, 1, 3, "0000:af:00.0"],
                [3, 0, 1, "0000:b2:00.0"],
            ],
        )

    return [
        dict(hosts=[node("a")], jobs=[_job("a", "check", [0]), _job("a", "check", [2])]),
        dict(hosts=[node("a")], jobs=[_job("a", "timing", [0]), _job("a", "check", [2])]),
        dict(hosts=[node("a", [3])], jobs=[_job("a", "timing", [1, 0], 1)]),
        dict(hosts=[node("a", [3])], jobs=[_job("a", "check", [1, 0], 1)]),
        dict(hosts=[node("a"), node("b")], jobs=[_job("b", "timing", [1]), _job("a", "timing", [1])]),
        dict(hosts=[node("a", stale=True)], jobs=[_job("a", "check", [1, 2])]),
        dict(hosts=[node("a")], jobs=[_job("a", "check", [1, 2], 1), _job("a", "timing", [1], 1)]),
        dict(hosts=[node("a")], jobs=[_job("a", "check", [0, 2]), _job("a", "timing", [1])]),
        dict(hosts=[node("a")], jobs=[_job("a", "check", [0, 2]), _job("a", "check", [0, 2], 0)]),
        dict(hosts=[node("a", [0, 1])], jobs=[_job("a", "timing", [0, 1, 2])]),
    ]


def _choices(host, job):
    if host["epoch"] != host["sample_epoch"]:
        return {}
    result = {}
    for i, token in enumerate(host["parent_visible"].split(",")):
        if i not in job["allowed"]:
            continue
        (pci,) = (bus for slot, bus in host["runtime"] if slot == int(token))
        (card,) = (record for record in host["smi"] if record[3] == pci)
        claims = {
            (host["name"], phy)
            for board, _, phy, _ in host["smi"]
            if phy == card[2] or job["kind"] == "timing" and board == card[0]
        }
        if all(phy not in host["busy"] for _, phy in claims):
            result[i] = token, card[:2], claims, int(job["old"] is not None and job["old"] != i)
    return result


def _optimum(domains):
    score = None
    for options in product(*(d.values() for d in domains)):
        reservations = [x[2] for x in options]
        if len(set().union(*reservations)) != sum(map(len, reservations)):
            continue
        changes = sum(x[3] for x in options)
        if changes == 0:
            return 0
        if score is None or changes < score:
            score = changes
    return score


def verify(payload, prediction):
    hosts = {node["name"]: node for node in payload["hosts"]}
    domains = [_choices(hosts[j["host"]], j) for j in payload["jobs"]]
    if prediction is None:
        return _optimum(domains) is None
    if not isinstance(prediction, list) or len(prediction) != len(domains):
        return False
    used = set()
    cost = 0
    for options, row in zip(domains, prediction):
        if not isinstance(row, dict):
            return False
        position = row.get("task_device_id")
        if type(position) is not int or position not in options:
            return False
        token, pair, claims, delta = options[position]
        if (
            row.get("child_visible") != token
            or type(row.get("set_device")) is not int
            or row["set_device"]
        ):
            return False
        if row.get("smi") != pair or any(type(x) is not int for x in row["smi"]):
            return False
        lease = row.get("lease")
        if not isinstance(lease, list) or any(type(x) is not int for x in lease):
            return False
        if sorted(lease) != sorted(x[1] for x in claims) or used.intersection(claims):
            return False
        used.update(claims)
        cost += delta
    return cost == _optimum(domains)
