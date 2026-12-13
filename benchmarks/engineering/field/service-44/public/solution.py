"""Memory gate used by the two-revision launcher."""

MIB = 1024**2


def _profile(model, world, rank, cfg):
    groups = model["num_key_value_heads"] // world
    tokens = model["num_blocks"] * model["block_size"]
    layers = model["num_hidden_layers"] + 1
    windows = rank["windows"][str(cfg["max_num_batched_tokens"])]
    phase, _, tick, _, peak = max(windows, key=lambda window: window[-1])
    parts = {
        "kv": 4 * groups * model["head_dim"] * tokens * layers,
        "eplb": rank["expert_mib"] * cfg["num_redundant_experts"] * MIB,
        "hccl": len(rank["arenas"]) * cfg["HCCL_BUFFSIZE"] * MIB,
        "workspace": peak * MIB,
    }
    budget = (rank["free_mib"] - rank["fixed_mib"] - rank["margin_mib"]) * MIB
    return budget - sum(parts.values()), phase, tick, parts


def solve(payload):
    ranks = payload["ranks"]
    history = [
        [_profile(payload["model"], len(ranks), r, payload[rev]) for r in ranks]
        for rev in ("previous", "current")
    ]
    old, new = history
    i = min(range(len(ranks)), key=lambda idx: new[idx][0])
    room, phase, tick, parts = new[i]
    rollback = []
    if room < 0:
        rollback = [k for k in payload["current"] if payload["current"][k] != payload["previous"][k]]
    available = [row[0] for row in (old if rollback else new)]
    return {
        "incident": {
            "rank": i, "phase": phase, "tick": tick, "headroom_bytes": room,
            "delta_bytes": {k: parts[k] - old[i][3][k] for k in parts},
        },
        "rollback": rollback if min(available) >= 0 else None,
        "headroom_bytes": available if min(available) >= 0 else None,
    }
