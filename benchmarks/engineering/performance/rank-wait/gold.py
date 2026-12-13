from collections import Counter, defaultdict


def solve(payload):
    left, right = payload["window"]
    entries = defaultdict(dict)
    for card in payload["ranks"]:
        for kind, start, _, *key in card["events"]:
            if kind == "collective":
                entries[tuple(key)][card["id"]] = start + card["offset_ns"]
    done = {
        key: max(starts.values()) for key, starts in entries.items()
        if starts.keys() == set(payload["groups"][key[0]])
    }
    rows = {}
    for card in payload["ranks"]:
        events = defaultdict(Counter)

        def mark(kind, start, end):
            start, end = max(left, start), min(right, end)
            if start < end:
                events[start][kind] += 1
                events[end][kind] -= 1

        for kind, start, end, *key in card["events"]:
            start += card["offset_ns"]
            end += card["offset_ns"]
            if kind == "compute":
                mark("compute", start, end)
            elif tuple(key) not in done:
                mark("unknown", start, end)
            else:
                mark("wait", start, done[tuple(key)])
                mark("send", done[tuple(key)], end)

        counts = Counter()
        row = {field + "_ns": 0 for field in (
            "compute", "comm", "overlap", "exposed_comm", "active", "unknown", "wait", "busy"
        )}
        last = left
        for now in sorted(events):
            duration = now - last
            compute = counts["compute"] > 0
            comm = counts["send"] + counts["unknown"] + counts["wait"] > 0
            if compute:
                row["compute_ns"] += duration
            if comm:
                row["comm_ns"] += duration
                row["overlap_ns" if compute else "exposed_comm_ns"] += duration
            if compute or comm:
                row["busy_ns"] += duration
                if compute or counts["send"]:
                    row["active_ns"] += duration
                elif counts["unknown"]:
                    row["unknown_ns"] += duration
                else:
                    row["wait_ns"] += duration
            counts.update(events[now])
            last = now

        covered = 0
        ends = defaultdict(int)
        for pool, offset, size in sorted(card["regions"]):
            covered += max(0, offset + size - max(ends[pool], offset))
            ends[pool] = max(ends[pool], offset + size)
        row["accounted_bytes"] = covered
        row["untracked_bytes"] = max(0, card["used_bytes"] - covered)
        row["overreported_bytes"] = max(0, covered - card["used_bytes"])
        rows[card["id"]] = row
    best = max(row["active_ns"] for row in rows.values())
    candidates = sorted(rid for rid, row in rows.items()
                        if row["active_ns"] + row["unknown_ns"] >= max(1, best))
    return {"by_rank": rows, "candidates": candidates,
            "straggler": candidates[0] if len(candidates) == 1 else None}
