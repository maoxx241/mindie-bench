from fractions import Fraction


def solve(payload):
    width = payload["width"]
    inputs = payload["sources"]
    replies, selected = [], {}
    for device in payload["receivers"]:
        keys = [(lane["source"], pos) for lane in device["inbox"] for pos in lane["ids"][:lane["count"]]]
        partials = {key: [0] * width for key in keys}
        ends = [0, *device["ends"]]
        cursor = 0
        for group, expert in enumerate(device["experts"]):
            branches = [
                (s, i, slot, weight) for s, i in keys
                for slot, (e, weight) in enumerate(inputs[s]["tokens"][i]["routes"]) if e == expert
            ]
            count = ends[group + 1] - ends[group]
            for _ in range(count):
                row = device["rows"][cursor]
                s, i, slot, gate = branches[row["ordinal"]]
                contribution = [x * gate for x in row["value"]]
                selected[s, i, slot] = contribution
                partials[s, i] = [a + b for a, b in zip(partials[s, i], contribution)]
                cursor += 1
            cursor += -cursor % payload["tile"]
        replies.append([
            [partials[channel["source"], i] for i in channel["ids"][:channel["count"]]]
            for channel in device["inbox"]
        ])

    merged, dropped = [], []
    for s, source in enumerate(inputs):
        tokens = []
        for i in range(source["count"]):
            token = source["tokens"][i]
            terms = []
            for k, (e, _) in enumerate(token["routes"]):
                if e < 0:
                    continue
                if (s, i, k) in selected:
                    terms.append(selected[s, i, k])
                else:
                    dropped.append([s, i, k])
            answer = []
            for axis, base in enumerate(token["base"]):
                exact = Fraction(sum(vec[axis] for vec in terms), payload["norm"])
                answer.append(min(127, max(-128, base + round(exact))))
            tokens.append(answer)
        merged.append(tokens)
    return dict(returns=replies, dropped=dropped, combined=merged)
