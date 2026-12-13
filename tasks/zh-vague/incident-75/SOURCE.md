# incident-75

[Upstream PR #20120](https://github.com/vllm-project/vllm-ascend/pull/20120) fixes model-specific precision loss in MiniMax MXFP8 MoE.
The base is `5bd7714b5ef39315cc26867bc67826d42ac0760a`. The production diff in `9d5f26eac00fc4758c429e3662fbdbb373220775` is the gold repair.

This is a CPU behavioral test of the A5 software profile. It loads the production dispatchers, quantization policy and routing data classes. The fixture replaces HCCL and device operators with a local expert permutation, block quantizer, weighted inverse permutation and a diagonal expert transform. It uses real E4M3FN conversion and E8M0 byte views. The independent scalar reference selects a shared exponent by comparing a block peak against the representable boundary. The public values are from this reduced replay. They do not represent a device kernel, network measurement, or whole-model accuracy.

The verifier compares dispatched values and their scales after expert sorting and checks final BF16 output. It covers both dispatchers, input routing weights, prepared inputs, unrelated models and explicit communication settings. The equivalent repair handles communication at the operator call sites without changing the shared helper. The partial repair leaves default combine quantization active. The wrong repair loses token-specific scales.
