<p align="center">
  <img src="assets/brand/mindie-bench-logo.png" alt="mindie-bench logo" width="128" height="128">
</p>

<h1 align="center">MindIE Agent Benchmark (<code>mindie-bench</code>)</h1>

<p align="center">
  <strong>Evaluate MindIE Agent on functional failures, performance tuning and numerical accuracy in vLLM-Ascend.</strong>
</p>

<p align="center">
  <a href="./docs/releases/mindie-bench-0.4.24.en.md"><img src="https://img.shields.io/badge/release-v0.4.24-7045F5.svg" alt="Release v0.4.24"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Interface-CLI%20%7C%20Python%20API%20%7C%20HF%20Parquet-00ADD8" alt="CLI | Python API | HF Parquet">
  <img src="https://img.shields.io/badge/Target-Ascend%20NPU%20(A2%20910B%20%7C%20A3%20910C%20%7C%20A5%20950DT)-FF6B00" alt="Ascend NPU A2/A3/A5">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

[中文](README.md) · English

The [active task bank](benchmarks/engineering/acceptance.toml) groups problems by functionality, performance and accuracy. Give each participant one observable symptom, with workspace access and budget specified separately. An external judge scores behavior. Tool selection is left to the model.

| Study | Input and judge | Supported claim |
| --- | --- | --- |
| [Source repair](tasks/zh-vague) | Eight full historical vLLM-Ascend snapshots with observable symptoms. Git history, patches, private workloads and judges stay outside the workspace | Functional and regression checks on a CPU worker |
| [Service replay](benchmarks/engineering/field) | Six executable service fixtures with public traffic and independent hidden cases | Correctness, constraints and stability under the tested workloads |
| [Qwen4 decode](tasks/inference/qwen4_pd_decode) | Four hours, fixed prefill, exclusive decode allocation and alternating blind baseline/candidate rebuilds | Delivered D output tokens divided by total scored seconds and all leased physical D cards |

## Start a study

Use the source checkout on an assigned A3 or A2 server. The following commands produce a private controller plan and a synthetic harness check with zero model calls. Use fresh output directories.

```sh
uv sync --locked --extra export
uv run mindie-bench task-plan --repo . --output runs/plan.json
uv run mindie-bench demo --output runs/demo
uv run mindie-bench validate --tasks tasks/zh-vague --config configs/example.toml
```

Each host receives 16 repository sessions, 28 replay sessions and one hardware session. The three-host plan totals 135 sessions and 72 budgeted session-hours. Elapsed time depends on concurrency. Pin the candidate, client, model, effort, corpus, independent seeds and leases before admission. `task-plan` leaves authentication, allocation and service startup to the controller.

- G0 uses the native host. G1 adds tools. G2 adds the unified Agent's routing and knowledge. G3 measures reuse from independent seeds, with separate costs.
- Pair G0 and G2 on identical cases. Two replay tasks also include G1. The hardware race compares the selected configuration with its own service baseline.
- Freeze order and limits before launch. Preserve first attempts. Expose timeouts, infrastructure errors, unknown outcomes and blocked cells. Tool success is undefined when there are no calls.
- Audit a completed native matrix with `uv run mindie-bench task-metrics --input runs/matrix --output runs/metrics.json` for successes, timing, tokens, tool receipts and paired change.

## References

| Goal | Entry points |
| --- | --- |
| Calibrate difficulty, compare pairs and score | [Bank](docs/task-quality.md) · [Acceptance](docs/acceptance.md) |
| Configure the controller and verify patches | [Usage](docs/usage.md) · [Unified config](configs/unified.example.toml) · [CPU runtime](tasks/cpu/README.md) |
| Audit hardware measurements | [Race controller](tasks/inference/qwen4_pd_decode/README.controller.md) · [EP2](tasks/distributed/a3_ep2) · [GDN](tasks/native/a3_gdn_window) |
| Evaluate retrieval, reuse and releases | [Retrieval](benchmarks/retrieval/README.md) · [Offline evaluation](docs/offline-evaluation.md) · [Inference](docs/rsi-inference.md) · [Releases](docs/release-benchmarks.md) |
| Inspect isolation and receipts | [Design](docs/design.md) · [License](LICENSE) |
