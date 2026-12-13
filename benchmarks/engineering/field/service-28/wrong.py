"""Always pass cumulative boundaries including the leading zero."""


def solve(p):
    q, k = [0], [0]
    for r in p["requests"]:
        q.append(q[-1] + r["q"])
        k.append(k[-1] + r["kv"])
    return dict(
        actual_seq_lengths=q,
        actual_seq_lengths_kv=k,
        kv_carrier="device_tensor",
        sparse_mode=3,
        block_table=[r["blocks"] for r in p["requests"]] if p["pool"] else None,
    )
