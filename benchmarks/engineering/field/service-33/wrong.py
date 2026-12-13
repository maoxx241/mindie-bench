"""Dropping all proposals never advances a live request."""


def solve(event):
    return {"collective": "skip", "updates": []}
