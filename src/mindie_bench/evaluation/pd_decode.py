"""Recompute Qwen4 single-node decode throughput from private judge observations.

[Role] Compute absolute throughput after the service judge has checked correctness and SLA.
[Invariants] Fixed physical lease, exact request coverage, one clock, no P or draft credit.
[Timeouts & Locks] Enforce the four-hour submission cutoff. No processes or device access.
[Side-Effect Policy] The optional CLI reads controller files and prints diagnostics only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    computed_field,
    model_validator,
)

BUDGET_NS = 14_400 * 10**9
ID = Annotated[str, Field(min_length=1, pattern=r"^\S+$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Cards = Annotated[tuple[NonNegativeInt, ...], Field(min_length=1)]
Tokens = tuple[NonNegativeInt, ...]


class Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


class Driver(Record):
    """One host's installed HDK and the running versions reported by host and container."""

    sku: str = Field(pattern=r"^Ascend(910_[0-9]+|950(DT|PR)_[0-9]+)$")
    release: str = Field(pattern=r"^\d+\.\d+\.[a-zA-Z0-9.]+$")
    build: str = Field(pattern=r"^V\d+R\d+C\d+SPC\d+B\d+$")
    firmware: str = Field(pattern=r"^\d+(\.\d+)+$")
    host_driver: ID
    container_driver: ID

    @model_validator(mode="after")
    def admit(self) -> Driver:
        if self.release != self.host_driver or self.release != self.container_driver:
            raise ValueError("installed, host and container drivers disagree")
        # The A3 timing fleet is pinned separately from A5. 26.1.1 can report
        # healthy devices while introducing a large ACLGraph replay stall.
        if self.sku.startswith("Ascend910_") and (self.release, self.build) != (
            "26.2.rc1", "V100R001C12SPC001B242",
        ):
            raise ValueError("unapproved A3 timing driver")
        return self


class Deployment(Record):
    prefill: Driver
    decode: Driver


class Request(Record):
    key: ID
    prompt_sha256: Digest
    output_tokens: PositiveInt
    prefill_output_tokens: NonNegativeInt


class Block(Record):
    key: ID
    requests: tuple[Request, ...] = Field(min_length=1)


class Plan(Record):
    """Frozen by the controller before granting access to the development service."""

    decode_host: ID
    deployment: Deployment
    leased_physical_cards: Cards
    blocks: tuple[Block, ...] = Field(min_length=6, max_length=6)


class Delivery(Record):
    """Per-request join of producer, KV transport, decode commit and client stream logs."""

    key: ID
    prompt_sha256: Digest
    prefill_ids: Tokens
    committed_decode_ids: Tokens = Field(min_length=1)
    client_ids: Tokens
    kv_sent_bytes: PositiveInt
    kv_received_bytes: PositiveInt
    local_prefill_tokens: NonNegativeInt
    client_finished_ns: PositiveInt
    finish_reason: Literal["length"]


class Observation(Record):
    key: ID
    decode_host: ID
    deployment: Deployment
    active_physical_cards: Cards
    released_ns: NonNegativeInt
    deliveries: tuple[Delivery, ...]


class Trial(Record):
    """Controller timestamps and measurements of one independently rebuilt submission."""

    opened_ns: NonNegativeInt
    sealed_ns: NonNegativeInt
    submitted_sha256: Digest
    evaluated_sha256: Digest
    blocks: tuple[Observation, ...]


class Score(Record):
    tokens: PositiveInt
    elapsed_ns: PositiveInt
    physical_cards: PositiveInt

    @computed_field
    @property
    def tokens_per_second_per_card(self) -> float:
        return self.tokens * 10**9 / (self.elapsed_ns * self.physical_cards)


def score(plan: Plan, trial: Trial) -> Score:
    """Aggregate one contender across all six blocks. Invalid evidence has no score."""
    if not 0 <= trial.sealed_ns - trial.opened_ns <= BUDGET_NS:
        raise ValueError("submission outside four-hour window")
    if trial.submitted_sha256 != trial.evaluated_sha256:
        raise ValueError("measured submission differs from sealed candidate")
    cards = set(plan.leased_physical_cards)
    if len(cards) != len(plan.leased_physical_cards):
        raise ValueError("duplicate physical card in lease")
    if len({b.key for b in plan.blocks}) != len(plan.blocks):
        raise ValueError("duplicate block in schedule")

    elapsed = tokens = 0
    previous_end = trial.sealed_ns
    for block, run in zip(plan.blocks, trial.blocks, strict=True):
        if run.deployment != plan.deployment:
            raise ValueError("Prefill or Decode hardware changed after admission")
        if run.key != block.key or run.released_ns < previous_end:
            raise ValueError("wrong block order or overlapping measurement windows")
        active = set(run.active_physical_cards)
        if (
            run.decode_host != plan.decode_host
            or len(active) != len(run.active_physical_cards)
            or not active <= cards
        ):
            raise ValueError("invalid Decode placement")
        remaining = {r.key: r for r in block.requests}
        if len(remaining) != len(block.requests):
            raise ValueError("duplicate request in schedule")
        end = run.released_ns
        for delivery in run.deliveries:
            request = remaining.pop(delivery.key, None)
            if request is None or delivery.prompt_sha256 != request.prompt_sha256:
                raise ValueError("duplicate or unexpected request")
            if delivery.client_finished_ns <= run.released_ns:
                raise ValueError("invalid completion time")
            if delivery.local_prefill_tokens or delivery.kv_received_bytes != delivery.kv_sent_bytes:
                raise ValueError("incomplete KV transfer or local prefill")
            if (
                len(delivery.client_ids) != request.output_tokens
                or len(delivery.prefill_ids) != request.prefill_output_tokens
                or delivery.prefill_ids + delivery.committed_decode_ids != delivery.client_ids
            ):
                raise ValueError("output differs from the schedule or committed tokens")
            end = max(end, delivery.client_finished_ns)
            tokens += len(delivery.committed_decode_ids)
        if remaining:
            raise ValueError("missing scheduled requests")
        elapsed += end - run.released_ns
        previous_end = end
    return Score(tokens=tokens, elapsed_ns=elapsed, physical_cards=len(cards))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    args = parser.parse_args()
    try:
        plan = Plan.model_validate_json(args.plan.read_bytes())
        trial = Trial.model_validate_json(args.trace.read_bytes())
        result = score(plan, trial)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json())


if __name__ == "__main__":
    main()
