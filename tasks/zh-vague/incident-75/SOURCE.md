# incident-75

[Upstream PR #20120](https://github.com/vllm-project/vllm-ascend/pull/20120) fixes model-specific precision loss in MiniMax MXFP8 MoE.
The base is `5bd7714b5ef39315cc26867bc67826d42ac0760a`. The production diff in `9d5f26eac00fc4758c429e3662fbdbb373220775` is the gold repair.

This is a CPU behavioral test of the A5 software profile. It loads the production dispatchers, quantization policy and routing data classes. The fixture replaces HCCL and device operators with a local expert permutation, block quantizer, weighted inverse permutation and a diagonal expert transform. It uses real E4M3FN conversion and E8M0 byte views. The independent scalar reference selects a shared exponent by comparing a block peak against the representable boundary. The public values are from this reduced replay. They do not represent a device kernel, network measurement, or whole-model accuracy.

The verifier runs the production dispatch and MLP input builders and the non-fused first expert projection. A CPU identity operator captures the MXFP8 values, E8M0 scales and group counts passed to grouped matmul. This accepts both early quantization and BF16 dispatch followed by quantization at the expert. The explicit BF16 communication cases check dispatch and combine separately. Explicit compressed communication and prepared inputs must preserve an encoded payload through dispatch. Every case also checks final BF16 output.

The independent deferred repair exercises both dispatchers and applies the model scale policy at the first expert projection. The negative controls change only the expert scale, disable explicitly requested compression, or use the wrong transport scale. The holdout also covers input routing weights, unrelated models and configuration overrides. The equivalent repair handles communication at the operator call sites without changing the shared helper. The partial repair leaves default combine quantization active. The wrong repair loses token-specific scales.
