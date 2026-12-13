# incident-74

[Upstream PR #20079](https://github.com/vllm-project/vllm-ascend/pull/20079) fixes an SFA precision regression in mixed batches.
The base is `9ccd283e5b6968b0e889cd816efe9a9f442fe33a`.
The gold patch contains the production change in `9fa778e3578af37be320416d58f9c14906a08fdd`.

The public observations replay deterministic attention readouts. The verifier executes the pinned SFA, context-parallel SFA and shared context-parallel modules in separate namespaces. It preserves Python imports, typed records, helper definitions, metadata constructors and method resolution order. It substitutes device dependencies at the import boundary. It runs the metadata builder, native forward, KV exchange and packed store twice with distinct layer values. CPU collaborators replace the scheduler view, collective, projections, quantizers, device scatter and attention kernel. The values test row placement. Quantization accuracy, NPU latency and end-to-end model quality remain outside this replay.

An independent address reference assigns rows by request and rank, preserving padding, unowned tokens, neighboring rows and the separate Indexer mapping. Both precomputed and on-demand write layouts are accepted. A separate equivalent repair imports a typed slot record under an alias. Negative controls check a missing local binding and invalid compaction. The partial repair ignores participants without local prefill. The wrong repair uses the Indexer mapping for the main cache.
