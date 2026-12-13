"""Treat all preallocated runtime arenas as free and pool spare memory across ranks."""


def solve(p):
    ranks = p["ranks"]
    room = sum(r["free_mib"] - r["fixed_mib"] for r in ranks) * 1048576 // len(ranks)
    return {
        "incident": dict(
            rank=0, phase="profile_run", tick=0, headroom_bytes=room,
            delta_bytes=dict(kv=0, eplb=0, workspace=0, hccl=0),
        ),
        "rollback": [],
        "headroom_bytes": [room] * len(ranks),
    }
