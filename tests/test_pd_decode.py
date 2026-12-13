"""Recompute D throughput from synthetic P, D and client observations."""

from __future__ import annotations

import copy
import json
import sys

import pytest
from pydantic import ValidationError

from mindie_bench.evaluation.pd_decode import Plan, Trial, main, score

SECOND = 10**9


def example():
    """Two concurrent streams per block. Only two of four leased cards are active."""
    driver = dict(
        sku="Ascend910_9362", release="26.2.rc1", build="V100R001C12SPC001B242", firmware="9.2.0.2.200",
        host_driver="26.2.rc1", container_driver="26.2.rc1",
    )
    deployment = dict(prefill=driver.copy(), decode=driver.copy())
    plan = dict(decode_host="d1", deployment=deployment, leased_physical_cards=[0, 1, 2, 3], blocks=[])
    trace = dict(
        opened_ns=100,
        sealed_ns=100 + 14400 * SECOND,
        submitted_sha256="a" * 64,
        evaluated_sha256="a" * 64,
        blocks=[],
    )
    start = trace["sealed_ns"] + SECOND
    for index in range(6):
        key = f"block-{index}"
        requests = []
        deliveries = []
        for i in range(2):
            shared = dict(key=f"r-{i}", prompt_sha256=f"{index * 2 + i:064x}")
            prefill = [7] if i else []
            requests.append(dict(**shared, output_tokens=5, prefill_output_tokens=len(prefill)))
            ids = [7, 8, 9, 10, 11]
            deliveries.append(dict(
                **shared,
                prefill_ids=prefill,
                committed_decode_ids=ids[len(prefill):],
                client_ids=ids,
                kv_sent_bytes=128,
                kv_received_bytes=128,
                local_prefill_tokens=0,
                client_finished_ns=start + (index + i + 1) * SECOND,
                finish_reason="length",
            ))
        plan["blocks"].append(dict(key=key, requests=requests))
        trace["blocks"].append(dict(
            key=key, decode_host="d1", deployment=copy.deepcopy(deployment), active_physical_cards=[0, 1],
            released_ns=start, deliveries=deliveries[::-1],
        ))
        start += 100 * SECOND
    return plan, trace


def calculate(plan, trace):
    return score(Plan.model_validate_json(json.dumps(plan)), Trial.model_validate_json(json.dumps(trace)))


def test_wall_clock_excludes_inter_block_gaps_and_counts_all_leased_cards():
    plan, trace = example()
    result = calculate(plan, trace)
    assert result.tokens == 6 * 9
    assert result.elapsed_ns == sum(range(2, 8)) * SECOND
    assert result.physical_cards == 4
    assert result.tokens_per_second_per_card == 0.5


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("change", [
    dict(host_driver="26.1.1"), dict(container_driver="26.1.1"), dict(host_driver="UNKNOWN"),
])
def test_inconsistent_driver_is_invalid_even_when_pinned(role, change):
    plan, trace = example()
    plan["deployment"][role].update(change)
    for block in trace["blocks"]:
        block["deployment"][role].update(change)
    with pytest.raises(ValidationError):
        calculate(plan, trace)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("release,build", [
    ("26.1.1", "V100R001C10SPC009B220"),
    ("25.5.1", "V100R001C23SPC006B220"),
])
def test_frozen_stack_is_selected_by_the_trial_not_a_global_driver_list(role, release, build):
    plan, trace = example()
    stack = plan["deployment"][role]
    stack.update(release=release, build=build, host_driver=release, container_driver=release)
    for block in trace["blocks"]:
        block["deployment"][role] = stack.copy()
    assert calculate(plan, trace).tokens == 54
    trace["blocks"][2]["deployment"][role]["build"] = "V100R001C12SPC001B242"
    with pytest.raises(ValueError, match="changed after admission"):
        calculate(plan, trace)


def test_driver_is_required_every_block_and_a5_uses_its_own_frozen_stack():
    plan, trace = example()
    a5 = dict(sku="Ascend950DT_9582", release="25.6.rc3", build="V100R001C12SPC103B201",
              firmware="9.2.0.103.201", host_driver="25.6.rc3", container_driver="25.6.rc3")
    plan["deployment"]["prefill"] = a5
    for block in trace["blocks"]:
        block["deployment"]["prefill"] = a5.copy()
    assert calculate(plan, trace).tokens == 54
    trace["blocks"][-1]["deployment"]["prefill"]["firmware"] = "9.2.0.103.202"
    with pytest.raises(ValueError, match="changed after admission"):
        calculate(plan, trace)
    del trace["blocks"][-1]["deployment"]
    with pytest.raises(ValidationError):
        calculate(plan, trace)


@pytest.mark.parametrize(("field", "value"), [
    ("sealed_ns", 100 + 14400 * SECOND + 1),
    ("sealed_ns", 99),
    ("evaluated_sha256", "b" * 64),
])
def test_only_the_candidate_sealed_within_four_hours_is_eligible(field, value):
    plan, trace = example()
    trace[field] = value
    with pytest.raises(ValueError):
        calculate(plan, trace)


@pytest.mark.parametrize(("field", "value"), [
    ("decode_host", "d2"),
    ("active_physical_cards", [0, 7]),
    ("active_physical_cards", [0, 0]),
    ("active_physical_cards", []),
    ("released_ns", 0),
    ("key", "block-5"),
])
def test_placement_and_order_are_frozen(field, value):
    plan, trace = example()
    trace["blocks"][0][field] = value
    with pytest.raises(ValueError):
        calculate(plan, trace)


@pytest.mark.parametrize(("field", "value"), [
    ("key", "r-0"),
    ("prompt_sha256", "f" * 64),
    ("client_finished_ns", 1),
    ("kv_received_bytes", 0),
    ("kv_received_bytes", 64),
    ("local_prefill_tokens", 1),
    ("finish_reason", "stop"),
    ("client_ids", [7, 8]),
    ("client_ids", [7, 8, 9, 10, 12]),
    ("committed_decode_ids", [8, 9, 10, 11, 12]),
    ("kv_sent_bytes", True),
])
def test_only_complete_transferred_and_delivered_sequences_count(field, value):
    plan, trace = example()
    trace["blocks"][0]["deliveries"][0][field] = value
    with pytest.raises(ValueError):
        calculate(plan, trace)


def test_cannot_reclassify_the_prefill_token_or_cherry_pick_fast_requests():
    plan, trace = example()
    deliveries = trace["blocks"][0]["deliveries"]
    slow = deliveries.pop(0)
    with pytest.raises(ValueError, match="missing scheduled"):
        calculate(plan, trace)
    deliveries.append(dict(slow, prefill_ids=[], committed_decode_ids=slow["client_ids"]))
    with pytest.raises(ValueError, match="output differs"):
        calculate(plan, trace)


def test_duplicate_cards_blocks_requests_missing_round_and_overlapping_intervals():
    plan, trace = example()
    with pytest.raises(ValueError, match="duplicate physical card"):
        calculate(dict(plan, leased_physical_cards=[0, 0, 1]), trace)
    with pytest.raises(ValueError, match="duplicate block"):
        calculate(dict(plan, blocks=plan["blocks"][:1] * 6), trace)
    with pytest.raises(ValueError):
        calculate(plan, dict(trace, blocks=trace["blocks"][:-1]))
    trace["blocks"][1]["released_ns"] = trace["blocks"][0]["released_ns"] + SECOND
    with pytest.raises(ValueError, match="overlapping"):
        calculate(plan, trace)
    plan["blocks"][0]["requests"] *= 2
    with pytest.raises(ValueError, match="duplicate request in schedule"):
        calculate(plan, trace)


def test_cli_outputs_only_recomputed_values_and_rejects_supplied_scores(tmp_path, monkeypatch, capsys):
    plan, trace = example()
    schedule, run = tmp_path / "plan.json", tmp_path / "trace.json"
    schedule.write_text(json.dumps(plan))
    run.write_text(json.dumps(trace))
    monkeypatch.setattr(sys, "argv", ["pd_decode", "--plan", str(schedule), "--trace", str(run)])
    main()
    assert json.loads(capsys.readouterr().out)["tokens_per_second_per_card"] == 0.5
    trace["tokens_per_second_per_card"] = 10000
    run.write_text(json.dumps(trace))
    with pytest.raises(ValidationError):
        Trial.model_validate_json(run.read_bytes())
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not capsys.readouterr().out
