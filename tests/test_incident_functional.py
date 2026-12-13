"""Exercise historical incident judges with and without the optional source mirror."""

import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from mindie_bench.evaluation.edit_scope import public_instruction
from mindie_bench.evaluation.oracle_freezer import check_probe, freeze_oracle
from mindie_bench.models import ExperimentConfig, Group, TaskSpec
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.profile_builder import build_profile
from mindie_bench.runner.trial_preflight import runtime_paths
from mindie_bench.runner.verifier import local_verifier
from mindie_bench.runner.worktree_slot import WorktreeSlot

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = {"incident-81": 1800, "incident-82": 2700, "incident-83": 3600}
# SHA-256s of production files at each upstream fix. Only the historical gold
# patch must reproduce these bytes. Candidate verdicts always use behavior.
UPSTREAM = {
    "incident-81": {
        "patch_multiproc_executor.py": "f68332c28260ad2d4e12294e61db48eba8f20f72058e7cbbb405fb404c500605",
    },
    "incident-82": {
        "mtp.py": "f73f73530077af9901982366f4e8b58656973dec5bbef60a1b98b991858ea7a4",
    },
    "incident-83": {
        "base_scheduler.py": "97fe8469fdcd3933225e5c05414d86bbd9310d5db77171479779e068680d35a3",
        "connector.py": "8e556d1b2b98f11f3aa6146c709eb23cf4e60a793fdd2e6fe4c96a055a64f7dd",
        "pull_scheduler.py": "6a7ec2389bead3307400120f1635bc2e85c9e71b1e623a327c1c21387f59b8ff",
    },
}
PATCHES = ("gold_patch", "equivalent", "partial", "wrong")
INPLACE = ("method", "factory")
RUNNER = ("runner", "runner_partial")
EXTRA_CONTROLS = {"incident-81": INPLACE + RUNNER, "incident-82": ("returned", "late")}


@pytest.mark.parametrize("task_id", BUDGETS)
def test_incident_privacy_and_pins(task_id):
    root = ROOT / "tasks/zh-vague" / task_id
    task = TaskSpec.load(root)  # Includes the sealed soundness receipt.
    assert task.task.evidence == "verified" and task.task.instance_id == task_id
    assert task.budget.timeout_sec == BUDGETS[task_id]
    assert set(task.environment) == {"l2"}
    env = tomllib.loads((root / "task.toml").read_text(encoding="utf-8"))["environment"]["l2"]
    assert env["repo_path"] == "../../../repositories/vllm-ascend"
    assert env["base_commit"] != task.task.source["fix_commit"]
    targets = task.mindie_knowledge.target_files
    assert {Path(path).name for path in targets} == UPSTREAM[task_id].keys()
    assert task.edit_scope.prefixes == ("vllm_ascend/",)
    assert not task.edit_scope.rejected(targets)
    assert task.edit_scope.rejected(["observations.json"]) == ["observations.json"]
    assert [file.name for file in (root / "environment").iterdir()] == ["observations.json"]
    observations = (root / "environment/observations.json").read_text(encoding="utf-8")
    assert len(json.loads(observations)["runs"]) >= 3
    symptom = (root / "instruction.md").read_text(encoding="utf-8").splitlines()
    assert len(symptom) == 1 and symptom[0].endswith("。")
    public = public_instruction(root, task=task) + observations
    for private in (*targets, task.task.source["fix_commit"], task.task.source["issue"], "gold_patch"):
        assert private not in public
    manifest = dict(freeze_oracle(root, task.oracle).files)
    assert {"task.toml", "verifier/test.sh", "verifier/verify.py"} <= manifest.keys()
    controls = PATCHES + EXTRA_CONTROLS.get(task_id, ())
    assert len({manifest[f"oracle/{name}.diff"] for name in controls}) == len(controls)


@pytest.mark.skipif(sys.platform != "linux", reason="the worker control uses Linux fork")
@pytest.mark.parametrize("task_id", BUDGETS)
def test_incident_control_without_checkout(task_id, tmp_path):
    root = ROOT / "tasks/zh-vague" / task_id
    (probe,) = TaskSpec.load(root).oracle.probes
    observed = subprocess.run(
        [arg.replace("{oracle}", str(root)) for arg in probe.command],
        env={**os.environ, "MINDIE_BENCH_PYTHON": sys.executable},
        cwd=tmp_path,
        capture_output=True,
        timeout=30,
    )
    assert check_probe(probe.name, observed.returncode, observed.stdout, probe)["status"] == "intact"


@pytest.mark.parametrize("task_id", BUDGETS)
def test_incident_judge_on_pinned_checkout(task_id, tmp_path):
    root = ROOT / "tasks/zh-vague" / task_id
    task = TaskSpec.load(root)
    source = task.environment["l2"]
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON") or not Path(source.repo_path).is_dir():
        pytest.skip("optional pinned vllm-ascend mirror and CPU runtime are unavailable")
    slot = WorktreeSlot(source, tmp_path / "workspace", root)
    pin = subprocess.run(
        [slot.git_exe, "-C", source.repo_path, "cat-file", "-e", source.base_commit + "^{commit}"],
        capture_output=True,
        timeout=30,
        **subprocess_window_kwargs(),
    )
    if pin.returncode:
        pytest.skip("this historical parent is absent from the local mirror")
    config = ExperimentConfig.load(ROOT / "configs/example.toml")
    profile = build_profile(tmp_path, task, Group.G0, config)
    oracle = freeze_oracle(root, task.oracle)
    try:
        workspace = slot.prepare()
        assert not (workspace / ".git").exists()
        assert (workspace / "observations.json").read_bytes() == (
            root / "environment/observations.json"
        ).read_bytes()
        targets = task.mindie_knowledge.target_files
        edited = set(targets)
        arms = ["original", *PATCHES, *EXTRA_CONTROLS.get(task_id, ())]
        if task_id == "incident-81":
            edited.add("vllm_ascend/worker/model_runner_v1.py")
            edited.add("vllm_ascend/eplb/core/eplb_worker.py")
            arms.extend(("bad_method", "bad_factory", "shared_context", "failing_context",
                         "shared_class", "broken_class"))
        if task_id == "incident-83":
            edited.add(Path(targets[0]).with_name("utils.py").as_posix())
            arms.extend(("bounded_retry", "shared_protocol", "broken_protocol"))
        if task_id == "incident-82":
            arms.extend(("typed_attention", "invalid_attention_import"))
        originals = {workspace / name: (workspace / name).read_bytes() for name in edited}
        for arm in arms:
            for path, data in originals.items():
                path.write_bytes(data)
            if arm != "original":
                patch = "gold_patch" if arm in {"bounded_retry", "shared_protocol", "broken_protocol"} else (
                    arm.removeprefix("bad_")
                )
                if arm in {"shared_context", "failing_context", "shared_class", "broken_class"}:
                    patch = "runner"
                if arm in {"typed_attention", "invalid_attention_import"}:
                    patch = "gold_patch"
                subprocess.run(
                    [slot.git_exe, "apply", "--no-index", str(root / "oracle" / f"{patch}.diff")],
                    cwd=workspace,
                    env={**profile.env, "GIT_CEILING_DIRECTORIES": str(workspace.parent)},
                    timeout=30,
                    check=True,
                    **subprocess_window_kwargs(),
                )
            if arm in {"typed_attention", "invalid_attention_import"}:
                path = workspace / targets[0]
                cls = "AscendQwen4ExpQSAAttention" if arm == "typed_attention" else "MissingAttention"
                start = b"from typing import Any"
                assert path.read_bytes().count(start) == 1
                path.write_bytes(path.read_bytes().replace(start, start + (
                    f"\nfrom .qsa import {cls} as Attention\n"
                    "from torch.nn import Module\n"
                    "from torch import Tensor\n"
                    "assert issubclass(Attention, Module) and not isinstance(None, Tensor)"
                ).encode()))
            if arm.startswith("bad_"):
                # Same dispatch, but still creates daemonic children.
                target = workspace / targets[0]
                code = target.read_bytes()
                assert code.count(b"daemon=False,") == 1
                target.write_bytes(code.replace(b"daemon=False,", b"daemon=True,"))
            if arm in {"shared_context", "failing_context", "shared_class", "broken_class"}:
                helper = next(p for p in originals if p.name == "eplb_worker.py")
                runner = next(p for p in originals if p.name == "model_runner_v1.py")
                operation = "yield" if arm == "shared_context" else "raise ValueError('planner unavailable')"
                if arm.endswith("_class"):
                    definition = (
                        f"\nENABLED: bool = {arm == 'shared_class'}\n"
                        "class ManagerScope:\n"
                        "    def __enter__(self):\n"
                        "        if not ENABLED: raise RuntimeError('planner unavailable')\n"
                        "    def __exit__(self, *args): return False\n"
                        "def manager_scope(): return ManagerScope()\n"
                    )
                else:
                    definition = (
                        "\nfrom contextlib import contextmanager\n"
                        "@contextmanager\ndef manager_scope():\n"
                        f"    {operation}\n"
                    )
                helper.write_bytes(originals[helper] + definition.encode())
                old = b"            self.manager = Manager()"
                new = (
                    b"            from vllm_ascend.eplb.core.eplb_worker import manager_scope as scope\n"
                    b"            with scope():\n    " + old
                )
                code = runner.read_bytes()
                assert code.count(old) == 1
                runner.write_bytes(code.replace(old, new))
            if arm == "bounded_retry":
                # Add a single application retry after a transport failure.
                # This must still drain, unlike the unbounded requeue control.
                target = next(p for p in originals if p.name == "pull_scheduler.py")
                code = target.read_text(encoding="utf-8")
                send = "                    self._send_done_recving(*request)"
                assert code.count(send) == 1
                retry = f"                    try:\n    {send}\n                    except RuntimeError:\n    {send}"
                target.write_text(code.replace(send, retry), encoding="utf-8")
            if arm in {"shared_protocol", "broken_protocol"}:
                # The helper is part of the submission, including in a refactor
                # that moves a shared protocol constant out of the scheduler.
                target = next(p for p in originals if p.name == "pull_scheduler.py")
                helper = target.with_name("utils.py")
                code = target.read_bytes()
                declaration = b'GET_META_MSG = b"get_meta_msg"'
                assert code.count(declaration) == 1
                target.write_bytes(code.replace(declaration, b"from .utils import GET_META_MSG"))
                if arm == "broken_protocol":
                    declaration = b'GET_META_MSG = b"unexpected"'
                helper.write_bytes(originals[helper] + b"\n" + declaration + b"\n")
            if arm == "gold_patch":
                assert {
                    Path(name).name: hashlib.sha256((workspace / name).read_bytes()).hexdigest()
                    for name in targets
                } == UPSTREAM[task_id]
            trial = tmp_path / arm
            trial.mkdir()
            result, record = local_verifier(
                root,
                workspace,
                profile,
                trial,
                task.budget.verifier_timeout_sec,
                runtime_paths(config, profile),
                slot=slot,
                oracle_manifest=oracle,
                oracle_contract=task.oracle,
            )
            scope = record["edit_scope"]
            assert not scope["rejected"] and set(scope["changed"]) <= edited
            assert bool(scope["changed"]) is (arm != "original")
            assert result.oracle_status == "intact" and not result.timed_out, (arm, result)
            assert (
                result.validation_scope == "cpu_behavior" and result.performance_status == "unmeasured"
            )
            expected = arm in {
                "gold_patch",
                "equivalent",
                "runner",
                "returned",
                "bounded_retry",
                "shared_protocol",
                "shared_context",
                "shared_class",
                "typed_attention",
                *INPLACE,
            }
            assert result.reward == float(expected) and result.correctness_verified is expected, (
                arm,
                result,
            )
            if not expected:
                assert result.error_type and result.failure_reason, (arm, result)
            if arm == "runner_partial":
                assert "record=true" in result.failure_reason, result
            if arm == "late":
                assert "decoder cache covers" in result.failure_reason, result
            if task_id == "incident-83" and arm == "wrong":
                assert "unreachable peer kept the completion queue active" in result.failure_reason, (
                    result
                )
    finally:
        slot.cleanup()
