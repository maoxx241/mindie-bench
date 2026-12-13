"""Validate disjoint native token counters. Never infer missing cache or billed usage."""

from __future__ import annotations

from typing import Literal

from mindie_bench.models import Tokens


def native_usage(host: Literal["agy", "dsh"], usage: object) -> Tokens:
    """Parse one DSH step or the final AGY ACP prompt response, never a context-size update.

    Preserve known partial counters for diagnostics. Reasoning is already in output.
    AGY supplies a mandatory total, DSH may omit it. If present, require exact equality.
    """
    if host not in ("agy", "dsh"):
        raise ValueError("Unsupported native token contract")
    if not isinstance(usage, dict):
        return Tokens()
    cache = "cached" if host == "agy" else "cache"
    names = ("inputTokens", cache + "ReadTokens", cache + "WriteTokens", "outputTokens")
    valid = {k: usage[k] for k in names if type(usage.get(k)) is int and usage[k] >= 0}
    inputs, reads, writes, output = (valid.get(k, 0) for k in names)
    total = sum(valid.values())
    complete = len(valid) == len(names) and total > 0 and output > 0
    if host == "agy" or "totalTokens" in usage:
        complete &= type(usage.get("totalTokens")) is int and usage["totalTokens"] == total
    reasoning = "thoughtTokens" if host == "agy" else "reasoningTokens"
    if reasoning in usage:
        complete &= type(usage[reasoning]) is int and 0 <= usage[reasoning] <= output
    return Tokens(
        input_uncached=inputs + writes,
        input_cached=reads,
        cache_creation=writes,
        output=output,
        complete=complete,
    )
