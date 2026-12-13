"""Calibrate performance symptoms using sealed CPU counters without inferring device speedups."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import task_hash
from mindie_bench.models import ExperimentConfig, TaskSpec, TerminalStatus
from mindie_bench.runner.sealed_patch import verify_patch

ROOT = Path(__file__).resolve().parents[1]
INCIDENTS = {
    65: ("这个模型跑得有点慢，帮我看看还能提多少。", 2700),
    66: ("为什么加了一倍的卡，性能反而下降了？", 3600),
}
PATCHES = ("gold_patch", "equivalent", "wrong", "partial")
OWNER_PATCHES = ("shared_owner", "stale", "routed", "retained")
CALLER_REGRESSIONS = ("skip_peer", "ignore_phase")


@pytest.mark.parametrize("number", INCIDENTS)
def test_performance_incident_visibility(number):
    task = ROOT / f"tasks/zh-vague/incident-{number}"
    spec = TaskSpec.load(task)
    prompt = (task / "instruction.md").read_text(encoding="utf-8").strip()
    assert (prompt, spec.budget.timeout_sec) == INCIDENTS[number]
    assert spec.edit_scope.prefixes == ("vllm_ascend/",)
    assert spec.task.evidence == "verified" and set(spec.environment) == {"l2"}
    public = (task / "environment/observations.json").read_text(encoding="utf-8")
    assert json.loads(public)["capture"]["method"].startswith("CPU replay")
    for private in (
        spec.task.source["fix_commit"], spec.task.source["issue"], spec.environment["l2"].base_commit,
        *spec.mindie_knowledge.target_files, "MulsAddPattern", "AscendEplbLayerState", "gold_patch",
    ):
        assert private not in public
    files = dict(freeze_oracle(task, spec.oracle).files)
    assert "environment/observations.json" not in files
    assert "oracle/SOURCE.md" in files and "verifier/verify.py" in files
    controls = PATCHES + OWNER_PATCHES + CALLER_REGRESSIONS if number == 66 else PATCHES
    assert len({files[f"oracle/{name}.diff"] for name in controls}) == len(controls)


@pytest.mark.parametrize(
    ("number", "control"),
    [(n, name) for n in INCIDENTS for name in ("original", *PATCHES)]
    + [(65, "fake_registration"), (66, "capture_guard"), (66, "capture_repeated")]
    + [(66, name) for name in (*OWNER_PATCHES, *CALLER_REGRESSIONS, "context_guard", "one_slot", "id_only")],
)
def test_performance_incident_sealed_counters(tmp_path, number, control):
    task = ROOT / f"tasks/zh-vague/incident-{number}"
    spec = TaskSpec.load(task)
    pin = spec.environment["l2"]
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON") or not Path(pin.repo_path).is_dir():
        pytest.skip("needs the pinned upstream repository and CPU PyTorch interpreter")
    original = control == "original"
    patch = task / "oracle" / f"{control}.diff"
    if original:
        patch = tmp_path / "empty.diff"
        patch.write_bytes(b"")
    if control == "fake_registration":
        # Another production pass wraps trace registration in vLLM's fake-mode decorator.
        content = (task / "oracle/gold_patch.diff").read_bytes()
        cls = b"+class MulsAddSharedFirstPattern"
        init = b"     def __init__(self, vllm_config: VllmConfig):"
        assert content.count(cls) == content.count(init) == 1
        content = content.replace(b"+73,34", b"+73,36").replace(b"+115,15", b"+117,15")
        content = content.replace(cls, b"+from vllm.compilation.passes.inductor_pass import enable_fake_mode\n" + cls)
        device = b"+        for pattern_type in ("
        assert content.count(device) == 1
        content = content.replace(b"+117,15", b"+117,16").replace(
            device, b"+        assert isinstance(vllm_config.device_config.device, torch.device)\n" + device,
        )
        patch = tmp_path / "registered.diff"
        patch.write_bytes(content.replace(init, b"+    @enable_fake_mode\n" + init))
    if control in {"capture_guard", "capture_repeated"}:
        # The same cache entry must be reused within a capture, never across captures.
        content = (task / "oracle/gold_patch.diff").read_bytes()
        key = b"+                _ALLGATHER_SOURCE_MASK_SLOTS,"
        marker = b"+# ForwardContext.additional_kwargs"
        assert content.count(marker) == content.count(key) == 1
        content = content.replace(b"+41,10", b"+41,12").replace(b"+129,36", b"+131,36").replace(
            marker, b"+from vllm.config import get_current_vllm_config\n"
            b"+from vllm_ascend.ascend_forward_context import _EXTRA_CTX\n" + marker,
        ).replace(
            key, b'+                f"{_ALLGATHER_SOURCE_MASK_SLOTS}:{get_current_vllm_config().use_v2_model_runner}'
            b':{_EXTRA_CTX.capturing}:{torch.npu.is_current_stream_capturing()}",',
        )
        lookup = b"+            forward_context = get_forward_context()"
        assert content.count(lookup) == 1
        content = content.replace(b"+131,36", b"+131,38").replace(
            lookup, b"+            from vllm_ascend.ascend_forward_context import get_forward_context as current\n"
            + lookup + b"\n+            assert current() is forward_context",
        )
        if control == "capture_repeated":
            branch = b"+            if token_mask is None:"
            assert content.count(branch) == 1
            content = content.replace(branch, b"+            if token_mask is None or _EXTRA_CTX.capturing:")
        patch = tmp_path / "capture.diff"
        patch.write_bytes(content)
    if control == "context_guard":
        # A real vLLM API guards forward-context access during warmup.
        content = (task / "oracle/equivalent.diff").read_bytes()
        line = b"+            context = get_forward_context()"
        assert content.count(line) == 1 and b"+125,24" in content
        patch = tmp_path / "guarded.diff"
        patch.write_bytes(content.replace(b"+125,24", b"+125,27").replace(
            line,
            b"+            from vllm.forward_context import ForwardContext, is_forward_context_available\n"
            b"+            assert is_forward_context_available()\n" + line
            + b"\n+            assert isinstance(context, ForwardContext)",
        ))
    if control in CALLER_REGRESSIONS:
        # A correct layer cannot compensate for suppressing the caller or the worker gate.
        content = (task / "oracle/gold_patch.diff").read_bytes() + patch.read_bytes()
        patch = tmp_path / "bad_caller.diff"
        patch.write_bytes(content)
    if control == "one_slot":
        content = (task / "oracle/routed.diff").read_bytes()
        key = b"(gather, dbo_current_ubatch_id())"
        assert content.count(key) == 1
        patch = tmp_path / "one_slot.diff"
        patch.write_bytes(content.replace(key, b"(gather, 0)"))
    if control == "id_only":
        content = (task / "oracle/retained.diff").read_bytes()
        entry = b"id(forward_context), forward_context,"
        assert content.count(entry) == 1
        patch = tmp_path / "expired.diff"
        patch.write_bytes(content.replace(entry, b"id(forward_context), None,"))
    proof = verify_patch(
        task, ExperimentConfig.load(ROOT / "configs/example.toml"), task_sha256=task_hash(task),
        oracle_sha256=freeze_oracle(task, spec.oracle).sha256, patch=patch,
        patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(), output=tmp_path / "replay",
    )
    passed = control in {
        "gold_patch", "equivalent", "shared_owner", "context_guard", "routed", "retained",
        "fake_registration", "capture_guard",
    }
    assert proof["source_commit"] == pin.base_commit and proof["cleanup_warning"] is None
    assert proof["terminal_status"] == (TerminalStatus.PASS if passed else TerminalStatus.FAIL)
    result = proof["result"]
    assert result["oracle_status"] == "intact" and not result["timed_out"]
    assert result["correctness_verified"] is passed and result["reward"] == float(passed)
    assert result["validation_scope"] == "cpu_behavior" and result["performance_status"] == "unmeasured"
    assert "measured_npu_speedup" not in result and "speedup_ratio" not in result

    # All negative patches hit the public count target. Only hidden workloads
    # and independent output checks can tell them apart from a complete fix.
    counters = result["observed_cpu_ablation"]
    data = json.loads((task / "environment/observations.json").read_text(encoding="utf-8"))
    if number == 65:
        window = data["current" if original else "reference"]
        assert counters["replay"]["total_dispatches"] == window["dispatches"]
        assert counters["replay"]["sites"] == window["output_tensors"]
        assert counters["replay"]["combined"] == (0 if original else window["output_tensors"])
        if passed:
            assert counters["graphs_verified"] >= 37
    else:
        assert counters["dp1_tp2"] == data["samples"][0]["collective_calls_by_rank"]
        window = data["samples"][1] if original else data["reference"]
        assert counters["dp2_tp2"] == window["collective_calls_by_rank"]
        if passed:
            assert counters["layers_checked"] >= 618 and not counters["excess_or_missing"]
        if control == "capture_repeated":
            assert counters["failed_phase"] == "capture"
            assert counters["first_budget_error"]["actual"] == [5, 0]
            assert counters["first_budget_error"]["expected"] == [1, 0]
        if control == "stale":
            assert counters["failed_phase"] == "draft_next"
        if control in CALLER_REGRESSIONS:
            assert counters["failed_phase"] == "remote"
        if control == "one_slot":
            assert counters["failed_phase"] == "dbo"
        if control == "id_only":
            assert counters["failed_phase"] == "context"
