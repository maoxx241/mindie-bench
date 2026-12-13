# incident-73

[Upstream PR #19070](https://github.com/vllm-project/vllm-ascend/pull/19070) fixes a regression in pooled MLA cache transfers.
The base is `8237ee6d690d1399bc6eb48ef5977ac2bd470f3f`.
The gold patch contains the production changes in `7e081f466da1b07ac6e5b757d8610fe774cdf0e9`.

The public observations are a deterministic CPU reduction of this incident. Uniform attention exposes missing KV rows as an output error. Each replay uses a fresh pool and matching producer and consumer versions. No model weights, NPU or backend timing are involved.

The private verifier runs the actual worker registration, database and batched address builders. A bounded copy over known PyTorch storage replaces backend I/O. A separate tensor-indexed reference checks every byte including padding, neighboring layers and unrequested tokens. The comparison permits different transfer order and segmentation when the resulting bytes, object offsets and registration ranges are valid.

The independent implementation always splits components by physical page. The partial control fixes full pages but retains incorrect partial writes. The wrong control expands registered regions alone. Tests replay all four patches and the original through the sealed L2 verifier.
