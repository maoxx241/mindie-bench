"""Keep the target-only engine without examining the measured alternatives."""


def solve(payload):
    base = next(p for p in payload["profiles"] if not p["next_n"])
    frames = {}
    for label, config in payload["traffic"].items():
        data = base["samples"][label]
        frames[label] = dict(
            cycle_us=data["target_us"] + data["post_us"],
            token_ids=data["target_ids"],
            checkpoint=[0] * len(config["seq_lens"]),
            seq_lens=[old + 1 for old in config["seq_lens"]],
        )
    return dict(engine=base["id"], frames=frames, draft_kv_slots=[], gain_bps=0)
