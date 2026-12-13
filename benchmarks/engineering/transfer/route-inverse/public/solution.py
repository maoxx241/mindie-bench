def solve(payload):
    width = payload["width"]
    outputs = [[token["base"].copy() for token in src["tokens"][:src["count"]]]
               for src in payload["sources"]]
    returned = []
    for card in payload["receivers"]:
        channels = []
        cursor = 0
        for channel in card["inbox"]:
            rank = channel["source"]
            answers = []
            for idx in channel["ids"][:channel["count"]]:
                token = payload["sources"][rank]["tokens"][idx]
                gate = next((weight for expert, weight in token["routes"] if expert in card["experts"]), 0)
                values = card["rows"][cursor]["value"] if cursor < len(card["rows"]) else [0] * width
                cursor += 1
                vector = [gate * v for v in values]
                answers.append(vector)
                for i, amount in enumerate(vector):
                    outputs[rank][idx][i] += round(amount / payload["norm"])
            channels.append(answers)
        returned.append(channels)
    return {"returns": returned, "combined": outputs, "dropped": []}
