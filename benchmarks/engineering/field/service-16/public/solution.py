"""Capacity estimator for the hybrid generation runner."""

from fractions import Fraction


def solve(payload):
    choices = []
    for profile in payload["profiles"]:
        frames, total = {}, Fraction()
        for name, shape in payload["traffic"].items():
            sample = profile["samples"].get(name)
            if not sample or sample["output"] != shape["reference"]:
                break
            cycle = sample["target_us"] + sample["post_us"]
            ids = sample["target_ids"]
            frames[name] = {
                "cycle_us": cycle,
                "token_ids": ids,
                "seq_lens": [old + len(row) for old, row in zip(shape["seq_lens"], ids)],
                "checkpoint": [profile["next_n"]] * len(ids),
            }
            total += Fraction(shape["demand_tokens"] * cycle, sum(map(len, ids)))
        else:
            if profile["next_n"] == 0:
                base = total
            choices.append((total, profile, frames))
    elapsed, best, frames = min(choices, key=lambda entry: entry[0])
    return {
        "engine": best["id"],
        "draft_kv_slots": [0] * best["next_n"],
        "frames": frames,
        "gain_bps": int((base / elapsed - 1) * 10000),
    }
