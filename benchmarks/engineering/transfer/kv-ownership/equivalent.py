from collections import Counter, defaultdict


def solve(payload):
    hs = payload["heads"]
    senders, receivers = payload["p_tp"], payload["d_tp"]
    src_len, dst_len = payload["p_page"], payload["d_page"]
    src_width = max(1, hs // senders)
    dst_width = max(1, hs // receivers)
    src_rep = max(1, senders // hs)
    dst_rep = max(1, receivers // hs)
    frames = []
    generations = {}
    pending = {}
    uses = Counter()
    for e in payload["events"]:
        rid, g = e["id"], e["generation"]
        touched, rows = set(), []
        previous = generations.get(rid, 0)
        if e["op"] == "open" and g > previous:
            generations[rid] = g
            for pages in pending.pop(rid, {}).values():
                touched.update(pages)
                uses.subtract(pages)
            needs = defaultdict(set)
            n = e["tokens"]
            cuts = {n, e["cached"]}
            for i in range(0, n, src_len):
                for sender in range(senders):
                    touched.add((sender, e["src"][sender][i // src_len]))
                if i > e["cached"]:
                    cuts.add(i)
            cuts.update(k for k in range(0, n, dst_len) if k > e["cached"])
            limits = sorted(cuts)
            for d in range(receivers):
                for j in range(dst_width):
                    head = d // dst_rep * dst_width + j
                    lane = (e["rotation"] + d % dst_rep) % src_rep
                    sender = head // src_width * src_rep + lane
                    for a, b in zip(limits, limits[1:]):
                        from_page = e["src"][sender][a // src_len]
                        to_page = e["dst"][d][a // dst_len]
                        needs[d].add((sender, from_page))
                        rows.append([d, to_page, a % dst_len, j, sender, from_page,
                                     a % src_len, head % src_width, b - a])
            if needs:
                pending[rid] = needs
                for pages in needs.values():
                    uses.update(pages)
        elif e["op"] != "open" and previous == g and rid in pending:
            targets = [e["rank"]] if e["op"] == "ack" else list(pending[rid])
            for d in targets:
                pages = pending[rid].pop(d, set())
                touched.update(pages)
                uses.subtract(pages)
            if not pending[rid]:
                del pending[rid]
        releases = [list(page) for page in sorted(touched) if uses[page] == 0]
        active = [[key, generations[key], sorted(pending[key])] for key in sorted(pending)]
        frames.append({"copies": rows, "pending": active, "released": releases})
    return {"frames": frames}
