# Incident 65 evidence

The parent of [vLLM-Ascend #19778](https://github.com/vllm-project/vllm-ascend/pull/19778)
is `0875da8bc578ab4bd65fa5aa544b212349d0214d`. The gold patch contains the production
pass change from `e205cc96198855ba917bea307ef544c9cfb1fc2d` only. The task exposes
the complete parent with no Git history and a normalized observation window.
The pinned MoE runner applies the routed scale before combining shared and routed
branches in `vllm_ascend/ops/fused_moe/fused_moe.py`.

The upstream deployment was GLM-5.2 W8A8C8, 1P1D. Its profile reported 25 main
forwards × 75 MoE layers = 1,875 kernel launches per TP rank after repair. The CPU
fixture uses a representative two-row BF16 activation at width 6,144 and scale 2.5.
The observation window labels graph values symbolically. The two counters were
reproduced with PyTorch 2.10 on an A3 host by invoking the pre- and post-patch
Inductor passes and executing their graphs. Each replay runs the same site 1,875
times. The stand-in CPU operator implements the two arithmetic steps, preserving
the intermediate dtype. The measured 3,750 to 1,875 change counts dispatcher
calls in this segment. No NPU kernel, accuracy, end-to-end throughput or latency
is measured by this task.

The hidden verifier reloads the pass for each model and tests both operand orders,
ordinary and singleton-list additions, varied shapes and scaling factors, alias
mutations, shared intermediate values, longer lists and disabled dtypes. It never
matches source text or particular pattern subclasses. The alternate patch uses
one parameterized class. The incorrect patch reverses the kernel inputs. The
partial patch only adds the form visible in the observation window.

Run `mindie-bench soundness --task tasks/zh-vague/incident-65 --config configs/example.toml --tier l2 --recheck --output <fresh-dir>`
with the pinned repository and CPU PyTorch interpreter available. The external
verifier records counts in `observed_cpu_ablation`.
