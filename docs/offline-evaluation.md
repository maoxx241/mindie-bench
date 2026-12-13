# 离线策略选择、机制回放与题目挖掘

策略选择和挖掘读取统一版 Agent 的 `corpora/` 根目录。其中 `corpus-manifest.json` 声明
`mindie-corpus/3`，`nodes/` 下的 Markdown 节点声明 `mindie-graded-unit/1`。节点标识、
修订号与文件路径必须一致。语料快照由控制器提供，模型看不到快照目录或判分脚本。

## 策略选择

```sh
mindie-bench strategy-selection-pilot --corpus tests/fixtures/strategy-corpora \
  --repetitions 2 --output /tmp/strategy-report.json
```

仓库内的 12 个公开节点只覆盖四个策略和依赖。换成真实语料时，把 `--corpus` 指向
Agent 的 `corpora/`。默认规则选择器只看候选导航卡，B 可见题面与已知条件，C 额外
可见决策前观测。条件未知、冲突、完整匹配分开记录。正文只在续跑时根据选定版本和
依赖加载，以每四个 UTF-8 字节约一个 token 估算正文预算。估计值不能充当模型计费证据。

默认命令仅比较选择决策。A 没有选择步骤，三组均未执行续跑，状态为 `not_executed`。
通过率、成本和设备时长必须由实际执行产生。成功的 `kb_explain` 回执可证明交付了指定
版本的完整正文，是否采用建议仍需独立行为证据。

## 机制回放

```sh
mindie-bench mechanism-replay --case M6-01 --prompt-only --output /tmp/public-prompt.json
mindie-bench mechanism-replay --case M6-01 --decision decision.json \
  --before-corpus before/corpora --after-corpus after/corpora --output /tmp/replay.json
```

M1 到 M5 只需要决策文件。M6-01 复核把已有节点的第 1 版压缩到第 2 版的决策。将
`revision.target_unit_id`、`previous_revision` 和 `old_conditions` 绑定到原节点，
`related_unit_snapshot.body_complete` 表示已获得完整正文。原正文最多 16 KiB，
新正文必须缩小且不超过 8 KiB。未提供两份快照时修订证据为 `unknown`，只给一份
会报错。控制器独立核对文件清单、条件、继承关系、修订和正文，核验决策中声明的
字节数及哈希。快照只能证明文件变化，无法证明产品执行了写入、失效旧引用或召回新内容。

## 挖掘与编译

```sh
mindie-bench mine --corpus MindIE-Agent/corpora --limit 12 --output /tmp/mined
mindie-bench mine --corpus MindIE-Agent/corpora --recipe recipe.json --output /tmp/compiled
```

挖掘读取干净的 Git 修订，逐文件比对节点与已提交内容，只生成候选记录。CPU 编译
使用 `mindie-bench-l2-recipe/2`，每项 `knowledge_evidence` 必须提供 `node_id`、
`revision`、完整文件的 `sha256`、`relation` 和取自正文的 `supporting_text`。
`no_hit` 必须列明这次提交的全部 `scope_node_ids`，并有明确的完整人工判断。
编译不会执行验证器。缺少与任务摘要一致的独立基线失败和参考通过回执时仍为候选。
