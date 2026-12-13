# Incident 66 evidence

The parent of [vLLM-Ascend #20726](https://github.com/vllm-project/vllm-ascend/pull/20726)
is `079348d48abd70f1da8e995c22b5a34daff9a2cc`. Only the production change in
`401f159483ae5775313b270028c2881f6dac66fa` is in the gold patch. The upstream
report concerns A5, BF16 Qwen3-30B-A3B-Instruct-2507, four cards, DP2/TP2, MRv2
and EPLB. Its 2,048-input, 128-output, concurrency-eight experiment amplified
collective repetition to study the overhead. It does not establish a measured
two-card to four-card throughput regression. No such latency is assigned here.

The observation is a controlled CPU reconstruction with PyTorch 2.10 on an A3
host. It holds the prefill workload fixed at 4,096 routed rows and 48 layers.
The selected AllGather path requires the prefill size to exceed MC2 capacity.
Every TP rank sees its DP rows, and the global physical-expert table is partitioned
over all ranks. With TP2, PCP1 and sequence parallelism off, DP1 has no DP
collective. DP2 reaches the transport 48 times per rank before repair and once
afterward. The counters exclude dispatch of activations and router logits.
They measure calls, without running a network or NPU kernel.

The verifier calls the checkout's `AscendRoutedExperts.forward_impl`, including
its choice of mask transport and invocation of `AscendEplbLayerState.record_load`.
It runs the production `PrepareAndFinalizeWithAllGather` mask path, tensor
operations and CPU `record_expert_tokens`. Fixed top-k routes, CPU activation
dispatch, expert outputs and peer transport stand in for device execution.
Independent checks cover source row order, padding, transport dtype, route
integrity and accumulated physical-expert histograms on every layer and rank.
Ordinary dispatch uses separate transport and both raw and prefix-sum counts.
The verifier exercises the checkout's `AscendEPLBController.set_batch_phase`
and `prepare_forward` on scheduled steps. Sampling is enabled on every such
step, including the case where only the peer qualifies for load collection.

The pinned `moe_comm_method.py` registry selects one communication object per
communication type and expert shape. All homogeneous layers in this replay
use its single prepare/finalize owner, as in `routed_experts.py`. The Ascend
state's `add_model` and propagation hooks run over a CPU substitute for the
[vLLM state](https://github.com/vllm-project/vllm/blob/24420b7a341af37a9bc3186e6fc6062512e0aa58/vllm/distributed/eplb/eplb_state.py).
Shared tensors are allocated at load time and recording runs under inference
mode. One draft padding tensor is bound to all layers as in the pinned
`target_dependent_ar/speculator.py`. The worker and speculator schedules are
CPU fixtures. The DBO case interleaves two slots in one forward context as in
`test_source_mask_is_not_shared_across_forwards_or_ubatches` in the upstream
fix. It exercises slot ownership without simulating concurrent device threads.

The CPU subset of [vLLM ForwardContext](https://github.com/vllm-project/vllm/blob/24420b7a341af37a9bc3186e6fc6062512e0aa58/vllm/forward_context.py)
provides the mutable class, availability guard, scoped lookup, static layer map,
microbatch slices and per-forward extension dictionary. Leaving each forward
releases the worker's context reference. In the isolated verifier interpreter,
only replay-issued contexts receive controlled integer identities. A weak
reference reserves each identity until the object dies. A new context can then
reuse the vacant identity regardless of the host allocator. Other objects
retain native identities. The verifier restores the native function on exit.

The alternate patch uses a per-context dictionary. The incorrect patch treats
padding as valid. The partial patch shares one slot across microbatches. Both
match the public unpadded case. A candidate must preserve the hidden accounting
and communication budget too.

Two additional controls distinguish safe ownership from stale reuse.
`shared_owner.diff` partitions a forward-local cache by transport, microbatch
and padding identity. `stale.diff` retains the same entries on the persistent
transport for drafts and must fail when the next forward changes eligibility.
The upstream regression test `test_consecutive_forwards_outside_the_controller_each_gather_a_mask`
exercises both draft generation and capture. Two draft forwards here change
the same source buffer in place. Warmup and graph capture use identical rows.
Neither pair passes through the controller between forwards, so a cache
cleared only by `prepare_forward` or `step` cannot satisfy the contract.

`routed.diff` implements reuse in the caller. Its single-slot variant must fail
the interleaved workload. `retained.diff` holds the live context alongside its
integer identity. Dropping that reference must expose stale reuse after the
context expires. Each of `skip_peer.diff` and `ignore_phase.diff` is applied
on top of the reference repair to test that suppressing a peer's load or
ignoring the controller's collection phase still fails.

Run `mindie-bench soundness --task tasks/zh-vague/incident-66 --config configs/example.toml --tier l2 --recheck --output <fresh-dir>`
with the pinned repository and CPU PyTorch available. Counts are returned as
`observed_cpu_ablation`.
