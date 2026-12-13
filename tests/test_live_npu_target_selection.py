"""Offline checks for independent A2 and A3 fixture resolution."""

from pathlib import Path

import pytest

pytest_plugins = ("pytester",)


@pytest.mark.tier0
def test_live_gate_discovers_only_required_hosts(pytester: pytest.Pytester):
    # Collect without executing any fixture (in particular, without opening SSH).
    items = pytester.getitems(Path(__file__).with_name("test_live_npu_gate_and_replay.py"))
    targets = {
        item.name: set(item.fixturenames) & {"a2_target", "a3_target"}
        for item in items
    }
    assert targets == {
        "test_live_a2_preflight_g0_artifacts_and_g1_lock_and_parallelism": {"a2_target"},
        "test_live_a2_end_to_end_mechanism_replay_and_graded_repository": {"a2_target"},
        "test_live_a3_dual_die_preflight_and_g0_artifacts": {"a3_target"},
        "test_live_a2_and_a3_strategy_selection_navigation_and_abc_cells": {"a2_target", "a3_target"},
    }


@pytest.mark.tier0
def test_a3_requires_eight_distinct_dual_die_packages():
    from test_live_npu_gate_and_replay import _assert_a3_topology

    def inventory(chips: list[int]) -> str:
        rows = [f"NPU ID : {card}\nChip Count : {count}" for card, count in enumerate(chips)]
        return "\n".join(["Total Count : 8", *rows, "| 0 Ascend910 | OK |"])

    valid = inventory([2] * 8)
    _assert_a3_topology(valid)
    with pytest.raises(AssertionError):
        _assert_a3_topology(inventory([1, 3] * 4))
    with pytest.raises(AssertionError):
        _assert_a3_topology(valid.replace("NPU ID : 7", "NPU ID : 6"))
