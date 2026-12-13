"""Replay a pinned MoE workload with stage barriers and one shared set of live HcclComms."""

from itertools import product
from random import Random

MC2 = "npu_moe_distribute_dispatch_v2"
A2A = "all_to_all_single"
STAGES = ("attention", "dispatch", "expert", "combine")


def _cluster(soc, local, zero, spare):
    ranks = list(range(16 if soc == "A2" else 32))

    def group(handle, size, order=ranks):
        return dict(comm=handle, buffer_mib=size, rank_order=order)

    main, extra = group("cc2", 256), group("cc8", 256)
    return dict(
        soc=soc,
        routed_experts=local * len(ranks),
        zero_experts=zero,
        fullmesh_v2=soc == "A3",
        spare_mib=spare,
        resident=["ep", "p5"],
        groups={
            "ep": main,
            "p4": dict(main),
            "p5": group("cc7", 128),
            "p6": extra,
            "p7": dict(extra),
            "p8": group("cc9", 512),
            "p9": group("cc0", 512, ranks[1:] + ranks[:1]),
        },
    )


def _times(*costs, hosts=2):
    return {k: [value] * hosts for k, value in zip(STAGES, costs)}


def _probe(
    key, route, group, durations, *, needed=128, zero=0, alg="default", sync="event_wait", digest="afe1"
):
    args = dict(comm_alg=alg, copy_expert_num=zero) if route == MC2 else dict(splits=sync)
    return dict(
        id=key, op=route, group=group, probe_us=durations, needed_mib=needed, output=digest, **args
    )


def _sample(*probes, repeats=3):
    return dict(
        phase="decode",
        repeats=repeats,
        reference="afe1",
        one_us=_times(70, 40, 120, 30, hosts=1),
        two_us={"attention": [45, 39], "dispatch": [142, 58], "expert": [62, 64], "combine": [66, 109]},
        probes=list(probes),
    )


def cases():
    fast, slow = _times(45, 35, 64, 32), _times(45, 72, 64, 55)
    mc = _probe("m", MC2, "p6", fast)
    a2a = _probe("s", A2A, "ep", slow)
    fixed = []
    for soc, local, zero, spare, override in [
        ("A2", 24, 0, 512, {}),
        ("A2", 32, 0, 512, {}),
        ("A3", 8, 0, 511, {}),
        ("A3", 8, 0, 512, {"needed_mib": 257}),
        ("A3", 8, 0, 512, {"group": "p4"}),
        ("A3", 8, 0, 1536, {"group": "p9"}),
        ("A3", 8, 0, 512, {"comm_alg": "fullmesh_v2"}),
        ("A3", 8, 1, 512, {"comm_alg": "fullmesh_v2", "copy_expert_num": 1}),
        ("A3", 8, 1, 512, {}),
        ("A3", 8, 1, 512, {"copy_expert_num": 1}),
        ("A3", 8, 0, 512, {"output": "f7ec"}),
    ]:
        fixed.append(
            dict(cluster=_cluster(soc, local, zero, spare), traffic=[_sample(a2a, {**mc, **override})])
        )
    for op, group in ((MC2, "p7"), (A2A, "p7"), (MC2, "p8")):
        first = _sample(_probe("q", op, group, fast), a2a, repeats=1)
        first["phase"] = "prefill"
        fixed.append(dict(cluster=_cluster("A3", 8, 0, 1024), traffic=[first, _sample(mc, a2a)]))
    fixed.append(
        dict(cluster=_cluster("A2", 16, 0, 256), traffic=[_sample({**a2a, "splits": "async_d2h"})])
    )
    # Identical time, distinct legal deployments. No positive stage delta in the control.
    control = _sample(mc, {**a2a, "probe_us": fast})
    control["two_us"] = _times(53, 39, 99, 29)
    fixed.append(dict(cluster=_cluster("A3", 8, 0, 512), traffic=[control]))
    return fixed


def _trace(seed):
    rng = Random(seed)
    soc = rng.choice(["A2", "A3", "A3"])
    local = rng.choice([8, 16, 24, 32] if soc == "A2" else [4, 8, 16])
    zero = rng.choice([0, 0, 1, 4])
    cluster = _cluster(soc, local, zero, rng.choice([256, 511, 512, 768, 1024, 1536]))
    cluster["fullmesh_v2"] &= bool(rng.randrange(4))
    # Rename group labels and permute the shard order, preserving handle aliasing.
    groups = cluster["groups"]
    labels = ["ep", *rng.sample([f"g{i}" for i in range(50)], len(groups) - 1)]
    ids = dict(zip(groups, labels))
    perm = rng.sample(groups["ep"]["rank_order"], len(groups["ep"]["rank_order"]))
    cluster["groups"] = {
        ids[k]: {**v, "rank_order": [perm[i] for i in v["rank_order"]]} for k, v in groups.items()
    }
    cluster["resident"] = [ids[k] for k in cluster["resident"]]
    traffic = []
    for j in range(rng.choice([2, 3, 4])):

        def measure(costs, hosts=2):
            return {
                k: [rng.randint(n * 7 // 10, n) for _ in range(hosts)] for k, n in zip(STAGES, costs)
            }

        shape = _sample(repeats=rng.randint(1, 8))
        shape["phase"] = "decode" if j else "prefill"
        scale = 1 if j else 5
        shape["one_us"] = measure([n * scale for n in (97, 40, 120, 43)], 1)
        shape["two_us"] = measure([n * scale for n in (66, 120, rng.randint(76, 248), 135)])
        digest = shape["reference"] = f"{rng.randrange(65536):04x}"
        for key in rng.sample(range(10, 100), 5):
            route = rng.choice([A2A, MC2, MC2])
            group = rng.choice(
                ["ep", "p6", "p8"] if route == A2A else ["p4", "p5", "p6", "p7", "p8", "p8", "p9"]
            )
            costs = [66, rng.randint(20, 126), rng.randint(78, 166), rng.randint(24, 129)]
            shape["probes"].append(
                _probe(
                    f"b{key}",
                    route,
                    ids[group],
                    measure([n * scale for n in costs]),
                    needed=rng.choice([120, 192, 256, 272, 320]),
                    zero=zero if rng.randrange(6) else zero + 1,
                    alg=rng.choice(["default", "default", "fullmesh_v2"]),
                    sync=rng.choice(["async_d2h", "event_wait", "blocking_d2h"]),
                    digest=digest if rng.randrange(7) else digest[::-1],
                )
            )
        traffic.append(shape)
    return dict(cluster=cluster, traffic=traffic)


def _admitted(cluster, sample, option):
    group = cluster["groups"][option["group"]]
    if sample["reference"] != option["output"] or group["buffer_mib"] < option["needed_mib"]:
        return False
    order = group["rank_order"]
    if order != cluster["groups"]["ep"]["rank_order"]:
        return False
    if option["op"] == A2A:
        return option["splits"] != "async_d2h"
    if cluster["soc"] == "A2" and cluster["routed_experts"] > 24 * len(order):
        return False
    if cluster["zero_experts"] != option["copy_expert_num"]:
        return False
    if option["comm_alg"] == "fullmesh_v2":
        return cluster["fullmesh_v2"] and not cluster["zero_experts"]
    return True


def _installs(payload):
    traffic, cluster = payload["traffic"], payload["cluster"]
    groups = cluster["groups"]
    resident = {groups[name]["comm"] for name in cluster["resident"]}
    choices = [[None] + [p for p in row["probes"] if _admitted(cluster, row, p)] for row in traffic]
    for selected in product(*choices):
        handles = {}
        used = {A2A: set(resident), MC2: set()}
        elapsed = 0
        for shape, probe in zip(traffic, selected):
            trace = shape["two_us"]
            if probe is not None:
                trace = probe["probe_us"]
                group = groups[probe["group"]]
                comm = group["comm"]
                used[probe["op"]].add(comm)
                if comm not in resident:
                    handles[comm] = group["buffer_mib"]
            elapsed += shape["repeats"] * sum(map(max, trace.values()))
        hbm = 2 * sum(handles.values())
        if hbm <= cluster["spare_mib"] and not used[MC2].intersection(used[A2A]):
            yield elapsed, hbm, [p["id"] if p else None for p in selected]


def verify(payload, prediction):
    if not isinstance(prediction, dict) or not isinstance(prediction.get("delta_us"), dict):
        return False
    values = prediction["delta_us"]
    if any(
        type(v) is not int
        for v in (*values.values(), prediction.get("projected_us"), prediction.get("extra_mib"))
    ):
        return False
    deltas = {
        stage: sum(
            row["repeats"] * (max(row["two_us"][stage]) - max(row["one_us"][stage]))
            for row in payload["traffic"]
        )
        for stage in STAGES
    }
    if values != deltas or "critical" not in prediction:
        return False
    peak = max(deltas.values())
    causes = [key for key in STAGES if deltas[key] == peak] if peak > 0 else [None]
    if prediction["critical"] not in causes:
        return False
    target = (prediction["projected_us"], prediction["extra_mib"], prediction.get("builds"))
    found = False
    for offer in _installs(payload):
        if offer[0] < target[0]:
            return False
        found |= offer == target
    return found
