# 日期级研究适配器

日期级研究是独立的 `routing_research` 模式。它复用主框架的任务合同、版本指纹、模型回执、生成与修复结构、审核放行规则和沙箱。日期只有一个观测，适配器使用开发期的时间序列桶差和 RankIC。论文的 21 个股票截面 agent、五项截面 fitness、80/32/96 池和子周期留在论文主入口。交易动作、净增量和最后的采用判定由调用方负责。

任务合同必须说明 A 与 B 的动作及唯一差别，同时声明历史条件统计只是状态输入。审核放行绑定真实候选 ID、源码 SHA-256 和 TaskSpec 哈希。组间价差或净兑现差不能被当成两个专家的收益。任一审核记录缺失、失败或身份错误时，该源码版本无法作为父代，也进不了开发候选池。代码修复后重新执行静态、数值、PIT 和逻辑检查。

## 兼容与恢复

旧阶段工作目录可作读取证据。如果原调用合同只给匿名 A/B 和归一化金额，则需要补 [TaskSpec](task_spec.example.json)，使用新的 checkpoint 目录和研究 ID，并记录 `--parent-run-id`。原先的 `--reference-amount` 用合同里的 `objective.normalization` 代替。旧 V2 的开发、动作与回测结果继续依原始记录，新增审核适用于后续生成。

```bash
python -m coalpha.routing_campaign \
  --development .local/development \
  --checkpoint .local/routing-audit-next \
  --task-spec .local/my-task.json \
  --scope routing-audit-next --parent-run-id prior-campaign --batch 1
```

开发输入包含 `identity.json`、`state.parquet` 和 `target.parquet`。当前适配器预设要求输入物理截断至 2021 年 12 月 31 日。数据目录的字段单位和历史窗口必须与合同一致。目标表至少有 `date`、`target`、`target_end` 和 `label_end_time`。原输入哈希、模型和任务都一致时，保持原命令及批号续跑。初始、变异和交叉仍按 18、16、16 规划，有效父代不足时使用独立生成。开发候选池没有交易采用含义。
