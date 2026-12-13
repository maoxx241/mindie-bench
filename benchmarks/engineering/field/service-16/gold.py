"""Plan reusable draft cache regions and choose by exact time at fixed output demand."""

from fractions import Fraction


def solve(payload):
    available = payload["runtime"]
    entries = []
    for profile in payload["profiles"]:
        k, graph = profile["next_n"], profile["graph"]
        if k + 1 > available["checkpoints"] or k > available["draft_cache"]:
            continue
        if graph:
            target, draft = graph["target"], graph["draft"]
            if target["entry"] == draft["entry"] or target["pool"] == draft["pool"]:
                continue
        frames = {}
        total = Fraction()
        for label, shape in payload["traffic"].items():
            n = len(shape["seq_lens"])
            if graph and (target["rows"] < (k + 1) * n or draft["rows"] < n):
                break
            sample = profile["samples"].get(label)
            if not sample or len(sample["draft_us"]) != k or sample["output"] != shape["reference"]:
                break
            cycle = sample["target_us"] + sum(sample["draft_us"]) + sample["post_us"]
            snapshots, sequences, lengths = [], [], []
            for proposed, verified, start in zip(
                sample["draft_ids"], sample["target_ids"], shape["seq_lens"]
            ):
                accepted = next((i for i, token in enumerate(proposed) if token != verified[i]), k)
                sequences.append(proposed[:accepted] + [verified[accepted]])
                snapshots.append(accepted)
                lengths.append(start + accepted + 1)
            frames[label] = dict(
                cycle_us=cycle, checkpoint=snapshots, token_ids=sequences, seq_lens=lengths
            )
            total += Fraction(cycle * shape["demand_tokens"], n + sum(snapshots))
        else:
            if not k:
                reference = total
            entries.append((total, profile["id"], list(range(k)), frames))
    time, engine, slots, frames = min(entries, key=lambda item: item[0])
    return dict(
        engine=engine, draft_kv_slots=slots, frames=frames, gain_bps=int(10000 * (reference / time - 1))
    )
