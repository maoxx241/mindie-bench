"""Enumerate admissible settings and use a right-edge witness from each allocation window."""

from itertools import product


def _peak(windows):
    def at(stage, tick):
        live = {
            storage: size
            for kind, storage, lo, hi, size in windows
            if stage == kind and lo <= tick < hi
        }
        return sum(live.values()) << 20, stage, tick

    return max(at(phase, end - 1) for phase, _, _, end, _ in windows)


def solve(p):
    hardware, shape = p["ranks"], p["model"]
    copies = len(hardware)
    layer = shape["num_key_value_heads"] * shape["head_dim"] * 4 // copies
    layer *= shape["num_blocks"] * shape["block_size"]
    pools = [{k: _peak(rows) for k, rows in r["windows"].items()} for r in hardware]
    capacity = [(r["free_mib"] - r["margin_mib"] - r["fixed_mib"]) << 20 for r in hardware]

    def usage(i, launch):
        lane = hardware[i]
        group = 0
        for dirs, depth, pad, unit in lane["arenas"]:
            demand = pad + dirs * depth * (launch["HCCL_BUFFSIZE"] << 10)
            group += -(-demand // unit) * (unit << 10)
        return {
            "kv": layer * (launch["num_speculative_tokens"] + shape["num_hidden_layers"]),
            "hccl": group,
            "workspace": pools[i][str(launch["max_num_batched_tokens"])][0],
            "eplb": lane["expert_mib"] * (launch["num_redundant_experts"] // copies) << 20,
        }

    def margins(launch):
        return [cap - sum(usage(i, launch).values()) for i, cap in enumerate(capacity)]

    a, b = p["previous"], p["current"]
    limits = margins(b)
    i = max(i for i, n in enumerate(limits) if n == min(limits))
    _, phase, tick = pools[i][str(b["max_num_batched_tokens"])]
    diff = {k: value - usage(i, a)[k] for k, value in usage(i, b).items()}
    info = dict(rank=i, phase=phase, tick=tick, headroom_bytes=limits[i], delta_bytes=diff)
    accepted = []
    for values in product(*[sorted({a[k], b[k]}) for k in b]):
        pick = dict(zip(b, values))
        free = margins(pick)
        if min(free) >= 0:
            flip = [k for k in reversed(pick) if pick[k] != b[k]]
            accepted.append((sum(p["loss"][k] for k in flip), len(flip), flip, free))
    _, _, undo, after = min(accepted, default=(0, 0, None, None))
    return dict(incident=info, rollback=undo, headroom_bytes=after)
