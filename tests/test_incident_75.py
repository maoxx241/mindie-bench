"""Calibrate the historical precision incident without exposing the verifier to foreground trials."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.io import task_hash
from mindie_bench.models import ExperimentConfig, TaskSpec, TerminalStatus
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.sealed_patch import verify_patch
from mindie_bench.runner.worktree_slot import WorktreeSlot

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/zh-vague/incident-75"
OBSERVATIONS = TASK / "environment/observations.json"
ACCEPTED = ("gold_patch", "equivalent", "deferred")
CONTROLS = (*ACCEPTED, "partial", "wrong")
PASSTHROUGH = {
    "omitted_dtype": 'kwargs_mc2.pop("y_dtype", None)',
    "null_dtype": 'kwargs_mc2["y_dtype"] = None',
    "wrong_dtype": 'kwargs_mc2["y_dtype"] = torch.bfloat16',
}
DEFERRED_ERRORS = {
    "wrong_expert_scale": ("scale_alg=get_dynamic_mx_quant_scale_alg()", "scale_alg=0"),
    "uncompressed": ("if token_dispatch_input.quant.comm_quant_mode is None:", "if True:"),
    "wrong_transport_scale": ("dst_type=torch.float8_e4m3fn, scale_alg=1", "dst_type=torch.float8_e4m3fn, scale_alg=0"),
}


def test_incident_75_public_boundary():
    spec = TaskSpec.load(TASK)
    assert (TASK / "instruction.md").read_text(encoding="utf-8").strip() == "这个模型输出精度不对"
    assert spec.budget.timeout_sec == 3600 and spec.task.evidence == "verified"
    assert spec.edit_scope.prefixes == ("vllm_ascend/",)
    evidence = OBSERVATIONS.read_text(encoding="utf-8")
    for secret in (*spec.mindie_knowledge.target_files, spec.environment["l2"].base_commit,
                   spec.task.source["fix_commit"], "DynamicMXQuantScaleAlg", "token_dispatcher.py", "gold_patch"):
        assert secret not in evidence
    private = dict(freeze_oracle(TASK, spec.oracle).files)
    assert "environment/observations.json" not in private
    assert len({private[f"oracle/{control}.diff"] for control in CONTROLS}) == len(CONTROLS)
    assert "verifier/verify.py" in private


@pytest.fixture
def pinned_source():
    source = TaskSpec.load(TASK).environment["l2"]
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON") or not Path(source.repo_path).is_dir():
        pytest.skip("requires the historical pin and a locked torch CPU interpreter")
    return source


def test_incident_75_observations_match_original(tmp_path, pinned_source):
    slot = WorktreeSlot(pinned_source, tmp_path / "workspace", TASK)
    try:
        workspace = slot.prepare()
        probe = subprocess.run(
            [os.environ["MINDIE_BENCH_CPU_PYTHON"], "-IB", str(TASK / "verifier/verify.py"), "--observations"],
            cwd=workspace, text=True, capture_output=True, check=True, timeout=180,
            env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}, **subprocess_window_kwargs(),
        )
    finally:
        slot.cleanup()
    rows = json.loads(probe.stdout)
    assert rows == json.loads(OBSERVATIONS.read_text(encoding="utf-8"))["runs"]
    for backend in ("AllGather", "MC2"):
        matches = [row["reference"] == row["observed"] for row in rows if row["backend"] == backend]
        assert matches == [True, False]


@pytest.mark.parametrize(
    "control",
    ("original", *CONTROLS, "unconditional", "ignore_overrides", *DEFERRED_ERRORS, *PASSTHROUGH,
     "device_adaptor", "shifted_scales"),
)
def test_incident_75_sealed_replay(control, tmp_path, pinned_source):
    spec = TaskSpec.load(TASK)
    patch = TASK / "oracle" / f"{control}.diff"
    if control == "original":
        patch = tmp_path / "base.diff"
        patch.write_bytes(b"")
    elif control in {"device_adaptor", "shifted_scales"}:
        # Use the real A5 device interface for AllGather. A one-row shift must
        # still fail even if the payload, dtype and expert counts are correct.
        content = (TASK / "oracle/gold_patch.diff").read_bytes()
        call = (
            b"+            hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(\n"
            b"+                hidden_states, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.CEIL\n"
            b"+            )"
        )
        assert content.count(call) == 1
        content = content.replace(
            call,
            b"+            hidden_states, dynamic_scale = DeviceOperator.npu_dynamic_quant(\n"
            b"+                hidden_states, act_quant_type=torch.float8_e4m3fn, use_mxfp_quant=True\n"
            b"+            )",
        )
        if control == "shifted_scales":
            content = content.replace(b"+389,23", b"+389,24").replace(b"+416,6", b"+417,6")
            end = b"+            )\n         # Fuse the first dynamic quant"
            assert content.count(end) == 1
            content = content.replace(
                end, b"+            )\n+            dynamic_scale = dynamic_scale.roll(1, 0)\n"
                b"         # Fuse the first dynamic quant",
            )
        patch = tmp_path / f"{control}.diff"
        patch.write_bytes(content)
    elif control in DEFERRED_ERRORS or control in PASSTHROUGH:
        original = (TASK / "oracle/deferred.diff").read_text(encoding="utf-8")
        if control in PASSTHROUGH:
            before = "# Explicitly requested compressed communication still carries MXFP8."
            after = PASSTHROUGH[control]
        else:
            before, after = DEFERRED_ERRORS[control]
        assert original.count(before) == 1
        patch = tmp_path / f"{control}.diff"
        patch.write_text(original.replace(before, after), encoding="utf-8", newline="\n")
    elif control in {"unconditional", "ignore_overrides"}:
        # Both mutations should satisfy every public example, yet damage unrelated traffic.
        original = (TASK / "oracle/equivalent.diff").read_text(encoding="utf-8")
        if control == "unconditional":
            mutated = original.replace(") == 1", ") in (0, 1)")
        else:
            mutated = original.replace("not get_ascend_config().combine_quant_mode and "
                                       "combine_metadata.quant.comm_quant_mode is None", "True")
        assert mutated != original
        patch = tmp_path / f"{control}.diff"
        patch.write_text(mutated, encoding="utf-8", newline="\n")
    proof = verify_patch(
        TASK, ExperimentConfig.load(ROOT / "configs/example.toml"), task_sha256=task_hash(TASK),
        oracle_sha256=freeze_oracle(TASK, spec.oracle).sha256, patch=patch,
        patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(), output=tmp_path / "proof",
    )
    passed = control in ACCEPTED or control in {"omitted_dtype", "null_dtype", "device_adaptor"}
    result = proof["result"]
    assert proof["source_commit"] == pinned_source.base_commit and proof["cleanup_warning"] is None
    assert proof["terminal_status"] == (TerminalStatus.PASS if passed else TerminalStatus.FAIL), result
    assert result["oracle_status"] == "intact" and not result["timed_out"]
    assert result["validation_scope"] == "cpu_behavior" and result["performance_status"] == "unmeasured"
    assert result["correctness_verified"] is passed and result["reward"] == float(passed)
    if control == "original":
        assert "MC2 mixed: expert input, scale pairing, combine output" in result["failure_reason"]
        assert "AllGather mixed: expert input, scale pairing, combine output" in result["failure_reason"]
        assert "control:" not in result["failure_reason"]
    if control == "partial":
        assert "MC2 mixed: combine output" in result["failure_reason"]
        assert "AllGather" not in result["failure_reason"]
        assert "expert input" not in result["failure_reason"]
    if control == "wrong_expert_scale":
        failure = result["failure_reason"]
        for backend in ("MC2", "AllGather"):
            assert f"{backend} mixed: expert input, scale pairing, combine output" in failure
        assert "MC2 explicit:" not in failure and "AllGather prepared:" not in failure
    if control == "uncompressed":
        assert result["failure_reason"] == "MC2 explicit: AssertionError: missing compressed dispatch payload"
    if control == "wrong_transport_scale":
        assert result["failure_reason"] == "MC2 explicit: expert input, scale pairing, combine output"
    if control == "shifted_scales":
        assert "AllGather mixed: expert input, scale pairing, combine output" in result["failure_reason"]
        assert "MC2" not in result["failure_reason"]
    if control == "wrong_dtype":
        assert result["failure_reason"] == "MC2 explicit: AssertionError: incompatible MC2 passthrough dtype"
    if control == "wrong":
        assert "scale pairing" in result["failure_reason"]
    if control in {"unconditional", "ignore_overrides"}:
        failure = result["failure_reason"]
        assert "mixed:" not in failure and "control:" not in failure
        if control == "unconditional":
            assert "AllGather fallback:" in failure and "MC2 fallback:" in failure
        else:
            assert "MC2 forced: combine output" in failure and "MC2 explicit: combine output" in failure
