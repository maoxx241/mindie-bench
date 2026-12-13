在昇腾上开 DCP=4、MTP=5 跑投机解码，满并发和全图预热时都碰到了长度不匹配。请修复这两条路径，并保持原有的调度上限、并行度和投机步数。

```text
ValueError: could not broadcast input array from shape (110,) into shape (104,)
RuntimeError: The expanded size of the tensor (8200) must match the existing size (8208) at non-singleton dimension 0. Target sizes: [8200]. Tensor sizes: [8208]
```

验收会改变请求上限、调度 token 上限、DCP 和 MTP 档位，覆盖未开启投机、单步和多步。满批后每个请求继续产生的合法草稿位置都要有正确的本地 KV 地址或跨卡占位，不能截短输入、重复末项或在溢出时丢掉请求。

预热会把生产端的整段槽位缓冲交给每个投机步。各步需要能独立保存数据，序列长度与查询起点也要保留现有的全图补齐容量。允许按配置预留额外对齐空间。请在图捕获前确定容量，保持缓冲可复用。
