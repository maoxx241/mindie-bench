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

The verifier imports the pinned production `AscendEplbLayerState.record_load`,
tensor mask and histogram operations, `PrepareAndFinalizeWithAllGather` and CPU
`record_expert_tokens`. It supplies vLLM context, CPU op registration and peer
transport with checked row order, padding and dtype. It compares accumulated
loads with independent histograms for each layer and rank. Additional forwards
reuse the same state with new contexts and varying masks. Interleaved DBO slots,
draft padding, inactive local and peer recording, sequence parallelism and the
ordinary prefix-sum path are covered. Interleaving is deterministic and does
not claim to verify thread scheduling on device.

The alternate patch uses a per-context dictionary. The incorrect patch treats
padding as valid. The partial patch shares one slot across microbatches. Both
match the public unpadded case. A candidate must preserve the hidden accounting
and communication budget too.

Run `mindie-bench soundness --task tasks/zh-vague/incident-66 --config configs/example.toml --tier l2 --recheck --output <fresh-dir>`
with the pinned repository and CPU PyTorch available. Counts are returned as
`observed_cpu_ablation`.
