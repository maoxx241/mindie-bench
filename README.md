<p align="center">
  <img src="assets/brand/mindie-bench-logo.png" alt="mindie-bench logo" width="128" height="128">
</p>

<h1 align="center">MindIE Agent Benchmark (<code>mindie-bench</code>)</h1>

<p align="center">
  <strong>用 vLLM-Ascend 的功能故障、性能优化和精度问题，评估 MindIE Agent 的任务成功数、工具可靠性与交付成本。</strong>
</p>

<p align="center">
  <a href="./docs/releases/mindie-bench-0.4.24.md"><img src="https://img.shields.io/badge/release-v0.4.24-7045F5.svg" alt="Release v0.4.24"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Interface-CLI%20%7C%20Python%20API%20%7C%20HF%20Parquet-00ADD8" alt="CLI | Python API | HF Parquet">
  <img src="https://img.shields.io/badge/Target-Ascend%20NPU%20(A2%20910B%20%7C%20A3%20910C%20%7C%20A5%20950DT)-FF6B00" alt="Ascend NPU A2/A3/A5">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

中文 · [English](README.en.md)

[正式题单](benchmarks/engineering/acceptance.toml)按功能、性能、精度分层。每道题只向模型描述用户观察到的现象。控制器另行给出访问范围、工作区和预算，外部裁判根据实际行为判分。模型可以自行选择工具。

| 试验 | 输入与判据 | 可解释的结果 |
| --- | --- | --- |
| [完整工程](tasks/zh-vague) | 8 个固定版本的完整 vLLM-Ascend 快照。保留可查现场，隔离 Git 历史、补丁、裁判和隐藏输入 | 修复能否通过独立的 CPU 行为和回归检查 |
| [服务回放](benchmarks/engineering/field) | 6 道现象题。可执行服务、流量样本和公开对照，隐藏负载独立评分 | 正确性、约束满足情况和跨场景稳定性 |
| [Qwen4 单机 Decode](tasks/inference/qwen4_pd_decode) | 四小时，固定 Prefill，独占 Decode 物理卡，盲测交替重建基线与候选 | 实际送达的 D 输出 token 数除以总计分秒数和整场租用的 D 物理卡数 |

## 开始一次实验

在授权的 A3 或 A2 评测服务器上使用源码版。下列命令生成控制器私有计划并检查运行器。它们不调用模型。为每次执行选择新目录。

```sh
uv sync --locked --extra export
uv run mindie-bench task-plan --repo . --output runs/plan.json
uv run mindie-bench demo --output runs/demo
uv run mindie-bench validate --tasks tasks/zh-vague --config configs/example.toml
```

三端按队列并行。每端 16 个完整工程会话、28 个回放会话和 1 个真机配置赛会话，合计 135 个计划会话。会话预算合计 72 小时，并发时墙钟用时另计。正式开跑前还需固定产品与宿主版本、模型和推理档位、知识库、独立种子及资源租约。`task-plan` 不会登录宿主、分配设备或启动服务。

- G0 为裸宿主。G1 只开放工具。G2 使用统一版 Agent 的路由、工具和知识库。G3 用独立种子验证经验迁移，另算成本。
- 完整工程和回放以同题 G0/G2 为主。两道回放追加 G1。四小时题对照同一跑道的服务基线，单独计量。
- 预先冻结顺序和预算，保留每个首轮结果。超时、基础设施故障、未知和未启动项单列。工具未调用时成功率为空。
- 一次原生矩阵落盘后用 `uv run mindie-bench task-metrics --input runs/matrix --output runs/metrics.json` 核对成功数、耗时、Token、工具回执和配对净收益。

## 使用入口

| 目标 | 入口 |
| --- | --- |
| 了解难度、配对和判分 | [题库](docs/task-quality.md) · [验收口径](docs/acceptance.md) |
| 准备运行器并验证补丁 | [使用说明](docs/usage.md) · [统一版配置](configs/unified.example.toml) · [CPU 环境](tasks/cpu/README.md) |
| 复核真机计量 | [配置赛控制器](tasks/inference/qwen4_pd_decode/README.controller.md) · [EP2](tasks/distributed/a3_ep2) · [GDN](tasks/native/a3_gdn_window) |
| 验证检索、经验与发布 | [检索](benchmarks/retrieval/README.md) · [离线实验](docs/offline-evaluation.md) · [推理](docs/rsi-inference.md) · [发布](docs/release-benchmarks.md) |
| 理解隔离与回执 | [设计](docs/design.md) · [许可证](LICENSE) |
