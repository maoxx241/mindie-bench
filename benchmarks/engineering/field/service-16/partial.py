"""Account rejected prefixes and draft time, but admit every successful short canary."""

from fractions import Fraction


def solve(payload):
    best = None
    for candidate in payload["profiles"]:
        rows = {}
        total = Fraction()
        for label, shape in payload["traffic"].items():
            s = candidate["samples"].get(label)
            if not s or s["output"] != shape["reference"]:
                break
            used = []
            for d, t in zip(s["draft_ids"], s["target_ids"]):
                n = 0
                while n < len(d) and d[n] == t[n]:
                    n += 1
                used.append(n)
            us = s["target_us"] + sum(s["draft_us"]) + s["post_us"]
            emitted = [actual[: n + 1] for n, actual in zip(used, s["target_ids"])]
            rows[label] = dict(
                cycle_us=us,
                token_ids=emitted,
                checkpoint=used,
                seq_lens=[old + n + 1 for old, n in zip(shape["seq_lens"], used)],
            )
            total += Fraction(us * shape["demand_tokens"], sum(map(len, emitted)))
        else:
            if not candidate["next_n"]:
                base = total
            if best is None or total < best[0]:
                best = (total, rows, candidate)
    elapsed, frames, selected = best
    return dict(
        engine=selected["id"],
        frames=frames,
        draft_kv_slots=list(range(selected["next_n"])),
        gain_bps=int((base / elapsed - 1) * 10000),
    )
