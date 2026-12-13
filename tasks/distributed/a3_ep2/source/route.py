"""Rank-local top-2 MoE planner. Read one JSON batch and emit the two permutations."""

import json
import sys


def plan(request):
    rank = request["rank"]
    caps = request["capacity"]
    width = request["width"]
    peers = request["owners"]
    pack = [-1] * (2 * width)
    restore = [-1] * len(request["routes"])
    seen = [0] * len(caps)
    for route, expert in enumerate(request["routes"]):
        owner = peers[expert]
        base = owner * width + sum(caps[i] for i in range(expert) if peers[i] == owner)
        first = (request["step"] + expert) % 2
        position = 2 * seen[expert] + int(first != rank)
        seen[expert] += 1
        if position < caps[expert]:
            pack[base + position] = route
            restore[route] = base + position
    return {"pack": pack, "restore": restore}


if __name__ == "__main__":
    print(json.dumps([plan(request) for request in json.load(sys.stdin)]))
