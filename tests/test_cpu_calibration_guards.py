"""Exercise wrong in-scope repairs against pinned sources and the real CPU judges."""

import os
import subprocess
from pathlib import Path

import pytest

from mindie_bench.evaluation.oracle_freezer import freeze_oracle
from mindie_bench.models import ExperimentConfig, Group, TaskSpec
from mindie_bench.runner.host_platform import subprocess_window_kwargs
from mindie_bench.runner.profile_builder import build_profile
from mindie_bench.runner.trial_preflight import runtime_paths
from mindie_bench.runner.verifier import local_verifier
from mindie_bench.runner.worktree_slot import WorktreeSlot

ROOT = Path(__file__).resolve().parents[1]
SAMPLER = "vllm-ascend-sampler-triton-topk-unfiltered-zh"
W8A8 = "vllm-ascend-fused-moe-w8a8-heal-diff-zh"
ACLGRAPH = "vllm-ascend-aclgraph-capture-and-replay-zh"


@pytest.mark.parametrize("task_id", [SAMPLER, W8A8, ACLGRAPH])
def test_cpu_judge_rejects_semantically_wrong_repairs(task_id: str, tmp_path: Path):
    if not os.environ.get("MINDIE_BENCH_CPU_PYTHON"):
        pytest.skip("set MINDIE_BENCH_CPU_PYTHON to the locked torch CPU interpreter")
    root = ROOT / "tasks/zh-vague" / task_id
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
        subprocess.run(
            [slot.git_exe, "apply", "--no-index", str(root / "oracle/gold_patch.diff")],
            cwd=workspace,
            env={**profile.env, "GIT_CEILING_DIRECTORIES": str(workspace.parent)},
            timeout=30,
            check=True,
            **subprocess_window_kwargs(),
        )
        targets = task.mindie_knowledge.target_files
        target = workspace / targets[0]
        gold = target.read_text(encoding="utf-8")
        if task_id == SAMPLER:
            mutations = {
                "ignored_k": gold.replace(
                    "return _filter_logits_top_k_top_p(logits, k, p)",
                    "return _filter_logits_top_k_top_p(logits, None, p)",
                ),
                "shifted_ids": gold.replace(
                    "return gathered_vals, gathered_idx",
                    "return gathered_vals, gathered_idx.roll(1, dims=1)",
                ),
                "lost_scores": gold.replace(
                    "return logits\n\n\ndef _apply_top_k_top_p_pytorch",
                    "return logits.masked_fill(torch.isfinite(logits), 0.)\n\n\ndef _apply_top_k_top_p_pytorch",
                ),
            }
        elif task_id == ACLGRAPH:
            mutations = {
                "full_falls_back_to_eager": gold.replace(
                    "if aclgraph_runtime_mode == CUDAGraphMode.NONE or",
                    "if aclgraph_runtime_mode == CUDAGraphMode.FULL or",
                ),
                "replay_falls_back_to_eager": gold.replace(
                    "entry.aclgraph.replay()", "return self.runnable(*args, **kwargs)"
                ),
            }
        else:
            mutations = {
                "nonfinite": gold.replace(
                    "return hidden_states, before_gmm2_evt",
                    "return hidden_states * float('nan'), before_gmm2_evt",
                )
            }
        for name, code in {"gold": gold, **mutations}.items():
            assert name == "gold" or code != gold
            target.write_text(code, encoding="utf-8", newline="\n")
            trial = tmp_path / name
            trial.mkdir()
            assert sorted(slot.snapshot_patch(trial)) == sorted(targets)
            result, _ = local_verifier(
                root,
                workspace,
                profile,
                trial,
                task.budget.verifier_timeout_sec,
                runtime_paths(config, profile),
                slot=slot,
                oracle_manifest=oracle,
            )
            assert result.reward == (1.0 if name == "gold" else 0.0), (name, result)
            if name != "gold":
                expected_error = "AssertionError" if task_id == SAMPLER else "VerificationAssertionError"
                assert result.error_type == expected_error, (name, result)
    finally:
        slot.cleanup()
