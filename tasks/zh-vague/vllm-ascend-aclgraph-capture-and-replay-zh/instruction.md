在昇腾上以 FULL 模式运行 Decode，首次捕获 ACLGraph 时报 `ACL stream capture error: forbidden host-device synchronization`。即使绕过报错，变长批次复用图后输出也会逐步偏离 Eager，KV Cache 里还能看到错误更新。例如实际有 2 或 3 个 token，回放的是按 4 个 token 捕获的图。

请修复捕获和回放两条路径。保持 FULL 模式，同一个桶只捕获一次，之后的输入值可以改变，实际批次也可以缩小或重新增大。每步的有效输出和完整 K、V 缓存都应与 Eager 一致，不允许补齐位置污染其他请求。仓库中的 `tests/repro_aclgraph_runner.py` 提供一个可读的 CPU 复现，验收还会使用独立的桶大小和输入序列。
