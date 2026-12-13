DeepSeek-V4 在昇腾的 Model Runner V2 上开启 DSpark 投机解码后，dummy run 和 draft propose 先后失败。请从这两条错误定位并修复故障，同时保留其他投机方式的行为。

```text
TypeError: 'NoneType' object is not subscriptable
AttributeError: 'AscendDSAMetadataBuilder' object has no attribute 'block_size'
```

验收会覆盖多种流水线并行布局。DSpark、EAGLE、MTP 和使用独立草稿模型的路径，必须能在最后一级取到目标模型本轮完整的残差数据，包括最大批次，精度与模型一致。前面各级、不启用投机和仅靠 n-gram 的路径不能常驻这笔额外显存。

非因果并行草拟时，每条请求的所有草稿位置都要看到本请求的滑窗上下文和本次整段草稿。即使复用注意力元数据，也要能处理新一轮的页表与变长请求。测试会包含逻辑块与实际 KV 存储页大小不同的情况，检查每个有效位置，并要求保留现有的 128 列对齐与无效位置填充值，不能靠关闭 DSpark 或回退到其他推理方式解决。
