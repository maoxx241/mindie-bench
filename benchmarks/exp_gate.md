# 实验判定对照

在 bench 仓库分别对两个产品工作区运行同一脚本。输出目录必须是新路径。每轮生成 18 个相互独立的实验，使用临时账本、真实 CLI 和合成的六对 AB/BA 观测，无模型调用或设备访问。

```sh
python3 -B benchmarks/exp_gate.py --agent-root "$BASE" --output reports/exp-before
python3 -B benchmarks/exp_gate.py --agent-root "$FIXED" --output reports/exp-after
```

各自保留输入、初始化、记录和状态查询的标准输出。对比 `controls.json` 前先按 `case` 校验两端 `evidence_sha256` 一致。任一案例不符合预期时脚本退出 1。候选晋升要求即时判定为 `supported`、可以蒸馏并在新进程读取的账本中成为 `best_supported`。还需核对拒绝原因和每个实验的记录数。

- 3 个正例覆盖稳定收益、恰好达到目标以及守护负载边界。
- 15 个非晋升样本覆盖未提速、变慢、置信不足、顺序偏差、错误输出、守护负载退化、消融损失、重复块，以及最后一对发生降频、输出不符、复用执行或证据、混用负载或构建、指标为零。
- `median_only` 只判断观测吞吐比中位数是否达到 1.05。它是简化策略对照。模型裸跑、真实硬件收益和独立消融报告的可信度均需另外评估。

合成材料只留在评测控制器，不导入产品知识库。不要把多个受控扰动当作独立现场故障率样本。
