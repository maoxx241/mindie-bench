# A3 上的 Qwen4 四小时配置赛

用 [a3_controller.py](a3_controller.py) 管理一条独占跑道。每个宿主各用一个私有目录和一张 D 物理卡。三端共用相同的预热、开发和留出种子，各跑道预先指定 `ABBA` 或 `BAAB`。本场固定 P 的 PP2 和 D 的 DP2，只调 D 启动配置。

## 部署与调用

在已完成准入的 A3 Linux 主机上执行。令 `RUN` 指向原始租约目录，内含 `host.json`、`events.jsonl`、初始 P/D 启动记录及服务日志。令 `PRIVATE` 指向候选不可见的裁判目录。三端的 `SEEDS` 由裁判生成一次并私下分发，使用同一台主机的单调时钟执行每条跑道的控制和计量。用户指令单独取自 [instruction.md](instruction.md)，另附 [environment.md](environment.md) 的统一边界。将题面、边界与配置赛版本一起冻结。

```bash
cd tasks/inference/qwen4_pd_decode
umask 077
python3 -IB -c 'import json,secrets,sys
with open(sys.argv[1],"x") as f:
    json.dump({k:secrets.token_hex(32) for k in ("warm","develop","final")},f)' "$SEEDS"

ctrl=(python3 -IB a3_controller.py --root "$RUN" --private "$PRIVATE")
"${ctrl[@]}" open --host codex --card "$D_CARD" --order ABBA --seeds "$SEEDS"
"${ctrl[@]}" step
"${ctrl[@]}" submit --decision "$DECISION" --proposal "$PROPOSAL"
"${ctrl[@]}" audit
```

`open` 只调用一次。其余命令按上次响应的 `action` 选择。中断后以原目录执行 `step`，预算不会重置。

| action | 部署方操作 |
|---|---|
| `measure` | 把 `RUN / entry` 交给受信任工作进程。任务完成后调用 `step`。 |
| `await` | 已领取，等待同一任务生成回执，再调用 `step`。 |
| `propose` | 只把 `history` 写为候选的 `history.json`。本次 `decision` 由控制器保留，读取候选文件后执行 `submit`。 |
| `blocked` | 保留失败任务和原始证据。缺少回执时须查清原任务状态。 |
| `audit` | 执行 `audit`，由 [a3_audit.py](a3_audit.py) 从原始证据复算。通过后才写入私有 `score.json`。 |

部署方在原有服务管理代码中调用 [a3_worker.py](a3_worker.py) 的 `execute(entry_path, service)`。适配器实现 `status()`、`rebuild(config, until_ns, *, cache_root)`、`measure(phase, label, seed, until_ns)` 和 `capture(label, side, until_ns)`。重建只切换 D，返回时必须就绪。适配器将本次独占的空目录 cache_root 映射到 D 的 VLLM_CACHE_ROOT，status() 以 decode_cache_root 返回由实际进程环境核实的宿主路径。计量用相同版本的 [a3_pd.py](a3_pd.py) 写入 `measure-<label>`。主机快照须按独立审计器的 `check_capture` 留存设备、进程、锁、驱动与启动摘要。操作均遵守绝对截止时间。工作进程发布 `race-<id>/result.json`，候选无权修改这些文件。

## 候选协议

```json
{"retain":"base","try":[{"max_num_seqs":48},{"hccl_buffsize":512}],"reason":"分开测量并发上限和通信缓冲区对吞吐的影响"}
```

`retain` 必须是本次已通过实测的编号。`try` 最多三个配置，空数组表示提前封存。每个配置独立从基线补齐，重复项或无效项返回到下一次决策。参数边界见 `normalize()`。记录最后一次在时限内明确采纳的候选，保留各次决策与失败回执。开窗至封存最多 14,400 秒，含模型调用、排队、重启、预热、失败和重试。

每次 D 就绪后先跑 16 个预热请求和 12 道问答。开发集重复三轮，每轮 32 和 48 并发。封存后按预定顺序各重建两次基线 A 和候选 B，每次六块，四轮共保留八份测量前后快照。计分从全部 P 就绪后统一释放 D 开始，按总有效 D 输出 token 除以总 D 耗时和物理卡数。另保留端到端吞吐与分块配对结果。

测量客户端不复用空闲连接，不重发可能已由服务接收的请求。P 请求不齐时不释放 D，D 请求不齐时保留已返回的响应。错误记录含阶段、波内序号、异常类型、直接原因和该波耗时。负载请求必须自然生成到指定长度，提前停止会使整轮不合格。只有问答请求要求自然停止并精确答对。四轮任一轮不合格时不计算正式提升。更改客户端后须单独冻结复验方案，不得用复验替换原轮次。

定长负载要求直接输出简报。若开头出现系统角色标记、助手角色标记或助手身份指令，即使长度和词汇多样性合格，也拒绝计分。该检查只针对格式异常，不能证明通用回答质量。按测量脚本摘要区分版本，历史轮次保持原判，新规则可在原始响应上单独做回放。
