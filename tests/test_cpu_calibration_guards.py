"""Calibrate sealed CPU judges with independent controls against the pinned source trees."""

import ast
import os
import runpy
import subprocess
import tomllib
from pathlib import Path

import pytest
from cpu_judge_fixtures import JUDGES, judge_fixture

from mindie_bench.evaluation.edit_scope import public_instruction
from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.models import ExperimentConfig, Group, TaskSpec
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.profile_builder import build_profile
from mindie_bench.runner.trial_preflight import runtime_paths
from mindie_bench.runner.verifier import local_verifier
from mindie_bench.runner.worktree_slot import WorktreeSlot

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "tasks/zh-vague"
GUARDS = ["sampler", "aclgraph", "dspark", "mtp"]
PATCHES = ["gold_patch", "equivalent", "partial", "wrong"]
EXTRA_MUTATIONS = {
    "sampler": {
        "probability_underflow": (
            "rank_scores = logits",
            "rank_scores = logits.softmax(dim=-1, dtype=torch.float32)",
        ),
        "ignored_k": (
            "return _filter_logits_top_k_top_p(logits, k, p)",
            "return _filter_logits_top_k_top_p(logits, None, p)",
        ),
        "lost_scores": (
            "return logits\n\n\ndef _apply_top_k_top_p_pytorch",
            "return logits.masked_fill(torch.isfinite(logits), 0.)\n\n\ndef _apply_top_k_top_p_pytorch",
        ),
    },
    "aclgraph": {
        "full_falls_back_to_eager": (
            "if aclgraph_runtime_mode == CUDAGraphMode.NONE or",
            "if aclgraph_runtime_mode == CUDAGraphMode.FULL or",
        )
    },
    "dspark": {
        "stale_residual": (
            "if self._mtp_hidden_buffer is not None:",
            'if self._mtp_hidden_buffer is not None and not getattr(self, "_copied", False):\n'
            "            self._copied = True",
        ),
        "missing_draft_view": (
            'return getattr(self.model, "_mtp_hidden_buffer", None)',
            "return None",
        ),
        "stale_pages": (
            "self.block_table[: self.num_decodes],",
            'self.common_ratio_to_sas_metadata.setdefault("pages", self.block_table[: self.num_decodes]),',
        ),
        "stale_lengths": (
            "self.seq_lens[: self.num_decodes],",
            'self.common_ratio_to_sas_metadata.setdefault("lengths", self.seq_lens[: self.num_decodes]),',
        ),
    },
}


def test_cpu_guard_assets_are_not_registered_tasks():
    for filename in ("task.toml", "instruction.md", "soundness_receipt.json"):
        assert not list(JUDGES.rglob(filename))


def test_dspark_support_executes_predicates_with_immutable_method_tables():
    judge = runpy.run_path(str(JUDGES / "dspark/verifier/verify.py"))
    tree = ast.parse("""
ENABLED = frozenset({"dspark", "mtp"})
SKIP = frozenset(unknown())
class Method:
    disabled = frozenset(("ngram",))
    def needs_state(self, spec):
        return spec.method in ENABLED and spec.method not in self.disabled and spec.use_dspark()
""")
    namespace = {}
    cls = judge["load_class"](tree, "Method", namespace, "candidate.py")
    assert "SKIP" not in namespace
    assert isinstance(namespace["ENABLED"], frozenset)
    assert cls().needs_state(judge["Speculative"]("dspark", True, False))
    assert not cls().needs_state(judge["Speculative"]("mtp", True, False))
    assert not cls().needs_state(judge["Speculative"]("ngram", False, False))


def test_dspark_device_seam_preserves_a3_decode_inputs():
    judge = runpy.run_path(str(JUDGES / "dspark/verifier/verify.py"))
    device = judge["DecodeDeviceOperator"]
    cache = {"cu_seqlens_ori_kv": object()}
    fallback, compressed = object(), object()
    assert device.get_dsa_decode_cu_seqlens_ori_kv(
        cache, "cu_seqlens_ori_kv", [12, 15], 2, [0], fallback
    ) is fallback
    assert device.get_dsa_decode_cu_seqlens_cmp_kv(compressed) is compressed


@pytest.mark.parametrize("task_id", sorted(p.name for p in BANK.glob("incident-*")) + GUARDS)
def test_cpu_controls_are_private_and_portable(task_id: str, tmp_path: Path):
    root = judge_fixture(tmp_path, task_id) if task_id in GUARDS else BANK / task_id
    spec = TaskSpec.load(root)
    source = tomllib.loads((root / "task.toml").read_text(encoding="utf-8"))["environment"]["l2"]
    if task_id in GUARDS:
        assert spec.task.evidence == "synthetic"
        assert not (root / "soundness_receipt.json").exists()
    else:
        assert source["repo_path"] == "../../../repositories/vllm-ascend"
    assert Path(spec.environment["l2"].repo_path) == (ROOT / "repositories/vllm-ascend").resolve()
    prompt = public_instruction(root, task=spec)
    assert "vllm_ascend/" in prompt
    assert spec.edit_scope.rejected(["tests/repro_aclgraph_runner.py"]) == ["tests/repro_aclgraph_runner.py"]
    assert not spec.edit_scope.rejected(spec.mindie_knowledge.target_files)
    assert not any(name in prompt for name in spec.mindie_knowledge.target_files)
    manifest = dict(freeze_oracle(root, spec.oracle).files)
    assert len({manifest[f"oracle/{name}.diff"] for name in PATCHES}) == len(PATCHES)
    for path in (root / "verifier").iterdir():
        if path.suffix in {".sh", ".py"}:
            text = path.read_text(encoding="utf-8")
            assert "/Users/" not in text and "mindie-bench-cpu-runtime-" not in text


@pytest.mark.parametrize("task_id", GUARDS)
def test_cpu_judge_rejects_semantically_wrong_repairs(task_id: str, tmp_path: Path):
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON"):
        pytest.skip("set MINDIE_BENCH_CPU_PYTHON to the locked torch CPU interpreter")
    root = judge_fixture(tmp_path, task_id)
    task = TaskSpec.load(root)
    source = task.environment["l2"]
    if not Path(source.repo_path).is_dir():
        pytest.skip("the historical vllm-ascend repository is unavailable")
    config = ExperimentConfig.load(ROOT / "configs/example.toml")
    profile = build_profile(tmp_path, task, Group.G0, config)
    oracle = freeze_oracle(root, task.oracle)
    slot = WorktreeSlot(source, tmp_path / "workspace", root)
    try:
        workspace = slot.prepare()
        targets = task.mindie_knowledge.target_files
        original = {workspace / name: (workspace / name).read_bytes() for name in targets}
        extra = EXTRA_MUTATIONS.get(task_id, {})
        for name in ["original", *PATCHES, *extra]:
            for path, data in original.items():
                path.write_bytes(data)
            if name != "original":
                patch = "gold_patch" if name in extra else name
                subprocess.run(
                    [slot.git_exe, "apply", "--no-index", str(root / "oracle" / f"{patch}.diff")],
                    cwd=workspace,
                    env={**profile.env, "GIT_CEILING_DIRECTORIES": str(workspace.parent)},
                    timeout=30,
                    check=True,
                    **subprocess_window_kwargs(),
                )
            if name in extra:
                old, replacement = extra[name]
                [target] = [path for path in original if old in path.read_text(encoding="utf-8")]
                code = target.read_text(encoding="utf-8")
                target.write_text(code.replace(old, replacement, 1), encoding="utf-8", newline="\n")
            trial = tmp_path / name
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
            )
            changed = record["edit_scope"]["changed"]
            assert not record["edit_scope"]["rejected"]
            if name == "original":
                assert not changed
            elif name == "partial":
                assert changed and set(changed) <= set(targets)
            else:
                assert sorted(changed) == sorted(targets)
            expected = name in ("gold_patch", "equivalent")
            assert result.oracle_status == "intact" and not result.timed_out
            assert result.validation_scope == "cpu_behavior" and result.performance_status == "unmeasured"
            assert result.reward == float(expected), (name, result)
            assert result.correctness_verified is expected, (name, result)
            if not expected:
                assert result.error_type and result.failure_reason, (name, result)
                if name in {"stale_pages", "stale_lengths"}:
                    step = 1 if name == "stale_pages" else 2
                    assert f"DSpark storage slots differ on step {step}" in result.failure_reason
                if name == "probability_underflow":
                    assert "local scores for k=[2, 2, 2], p=None" in result.failure_reason
                if name in {"stale_residual", "missing_draft_view"}:
                    step = 1 if name == "stale_residual" else 0
                    assert f"target residual mismatch at step {step}" in result.failure_reason
    finally:
        slot.cleanup()
