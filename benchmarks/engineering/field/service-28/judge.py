"""Decode the submitted host metadata and compare token intervals and actual physical pages."""

from random import Random


def _trace(seed):
    rng = Random(seed)
    kind = rng.randrange(16)
    heads = rng.choice([1, 2, 4, 8])
    batch = rng.randint(1, 6)
    paged = kind in (1, 2, 3) or rng.random() < 0.6
    page = rng.choice((16, 32, 64))
    cols = rng.randint(1, 4)
    capacity = rng.randint(6, 61)
    reqs = []
    for i in range(batch):
        limit = min(256, page * cols)
        total = rng.choice([1, page, limit, rng.randint(1, limit)])
        current = total if kind in (4, 5) else rng.randint(1, min(total, 12))
        valid = [rng.randrange(capacity) for _ in range(0, total, page)]
        reserve = [
            rng.choice((-1, 0, capacity, rng.randrange(capacity))) for _ in range(cols - len(valid))
        ]
        reqs.append(
            dict(
                q=current,
                kv=total,
                blocks=valid + reserve[: rng.randint(0, len(reserve))] if paged else [],
            )
        )
    config = dict(block_size=page, columns=cols, num_blocks=capacity) if paged else None
    bad = rng.choice(reqs)
    if kind == 0:
        bad["q"], bad["kv"] = 2, 1
    elif kind == 1:
        bad["blocks"][0] = rng.choice([-1, capacity])
    elif kind == 2:
        bad["blocks"] = []
    elif kind == 3:
        bad["kv"] = min(256, cols * page + 1)
        if bad["kv"] <= cols * page:
            config["columns"] = cols - 1
    nq = heads * rng.choice([1, 2, 4, 8, 16])
    if kind == 6:
        heads, nq = 4, 10
    return dict(
        layout=rng.choice(("TND", "TND", "BSND")),
        backend=rng.choice(("torch.ops.npu", "npugraph_ex", "torchair", "ge_graph")),
        heads=nq,
        kv_heads=heads,
        requests=reqs,
        pool=config,
    )


def cases():
    def sample(layout, backend, rows, paged, **overrides):
        p = dict(
            heads=16,
            kv_heads=4,
            layout=layout,
            backend=backend,
            pool=dict(block_size=16, columns=3, num_blocks=10) if paged else None,
            requests=[dict(q=q, kv=k, blocks=b) for q, k, b in rows],
        )
        return {**p, **overrides}

    dense = [(4, 19, []), (2, 3, []), (6, 8, [])]
    paged = [(2, 33, [9, 0, 2]), (1, 16, [9, -1]), (4, 7, [1, 21, 0])]
    return [
        sample("TND", "npugraph_ex", dense, False),
        sample("TND", "torch.ops.npu", paged, True),
        sample("BSND", "ge_graph", paged, True),
        sample("BSND", "torchair", dense, False),
        sample("TND", "torchair", [(1, 1, [3]), (2, 2, [1, -1, -1])], True),
        sample("BSND", "torch.ops.npu", [(3, 3, []), (8, 8, [])], False),
        sample("TND", "npugraph_ex", [(1, 17, [1, -1])], True),
        sample("TND", "torchair", [(1, 49, [4, 3, 8])], True),
        sample("BSND", "ge_graph", [(1, 2, [10])], True),
        sample("BSND", "torch.ops.npu", [(3, 2, [])], False),
        sample("TND", "torch.ops.npu", dense, False, heads=10),
        sample("TND", "npugraph_ex", [(1, 33, [0, 7])], True),
    ]


def _possible(p):
    groups, remainder = divmod(p["heads"], p["kv_heads"])
    if remainder or groups == 0:
        return False
    pool = p["pool"]
    for request in p["requests"]:
        if request["q"] > request["kv"]:
            return False
        if pool:
            for logical in range(0, request["kv"], pool["block_size"]):
                index = logical // pool["block_size"]
                if index >= min(pool["columns"], len(request["blocks"])):
                    return False
                if request["blocks"][index] not in range(pool["num_blocks"]):
                    return False
    return True


def _decode(values, batch, packed):
    if not isinstance(values, list) or len(values) != batch or any(type(x) is not int for x in values):
        return None
    return [n - old for n, old in zip(values, [0] + values)] if packed else values


def verify(payload, prediction):
    if not _possible(payload):
        return prediction is None
    if not isinstance(prediction, dict) or "block_table" not in prediction:
        return False
    device_graph = payload["backend"] in ("ge_graph", "torchair")
    if prediction.get("kv_carrier") != ("device_tensor" if device_graph else "host_list"):
        return False
    records, pool = payload["requests"], payload["pool"]
    table = prediction["block_table"]
    if pool:
        if not isinstance(table, list) or len(table) != len(records):
            return False
        for row in table:
            if not isinstance(row, list) or len(row) != pool["columns"]:
                return False
            if any(type(k) is not int or k not in range(pool["num_blocks"]) for k in row):
                return False
    elif table is not None:
        return False
    packed = payload["layout"] == "TND"
    q = _decode(prediction.get("actual_seq_lengths"), len(records), packed)
    k = _decode(prediction.get("actual_seq_lengths_kv"), len(records), packed and pool is None)
    mode = prediction.get("sparse_mode")
    if q is None or k is None or type(mode) is not int or mode not in (2, 3):
        return False
    for i, request in enumerate(records):
        if (q[i], k[i]) != (request["q"], request["kv"]):
            return False
        for token in range(q[i]):
            # Compare the prefix of visible keys for each query, not one preferred mode id.
            cutoff = token + 1 if mode == 2 else k[i] - (q[i] - 1 - token)
            if cutoff != request["kv"] - request["q"] + token + 1:
                return False
        if pool:
            for logical in range(k[i]):
                column = logical // pool["block_size"]
                if table[i][column] != request["blocks"][column]:
                    return False
    return True
