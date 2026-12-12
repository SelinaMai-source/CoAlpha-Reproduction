# 日期级状态因子持续发现

日期状态预测两个匿名配置未来 20 个入场日的平均净收益之差。调用方提供按日期对齐的输入和已经成熟的配对标签，并负责经济检验、交易执行和采用决策。候选阶段有代码、时点和开发区分力三类独立证据。

## 论文与实现

框架复用 CogAlpha 的任务规格、LLM 生成、检查、修复及带血缘的改进流程。开发区分力用于选择变异或交叉的父代，独立审查查看代码和字段字典。搜索期间模型只读取开发数据。运行时的配置选择由调用方冻结并执行。 [CogAlpha 论文](https://aclanthology.org/2026.acl-long.538/)

| 论文层级 | 当前预设 |
|---|---|
| I 市场周期、II 尾部风险、IV 趋势与滞后 | 保留为有开发证据时可加入的假说。当前 IV 主要通过参考位置和分布偏移进入预设 |
| III 量价 | 资金流和封板的开盘与成交后兑现各有独立输入 |
| V 回撤与分形 | 本批没有单独提案槽 |
| VI 稳定性 | 本预设的日期级门控主任务 |
| VII 组合 | 交叉继续使用注册字段和历史上限。本批只归档到账的各代提案 |

每批计划 50 个提案槽，按初始 18、变异 16、交叉 16 调度。若某家族的开发父代不足，该家族对应槽继续独立生成。源码先验证 AST，再在已有 Bubblewrap 隔离环境中运行，并对日期前缀、缺失、数值输出和合并历史窗口做检查。同一 AST 的修复或重复公式保留血缘记录。执行侧另查相关性、真实动作和交易轨迹。

## 输入与恢复

`identity.json` 记录 `end`、`state_sha256`、`target_sha256` 和 `field_dictionary`。每个字段至少有 `unit`、`meaning` 和以交易日计的 `history`。当前预设使用截至 2021 年 12 月 31 日的开发快照。两个 Parquet 必须物理截断到该时间范围。

| 文件 | 必需列 |
|---|---|
| `state.parquet` | `date`、`g_flow`、`p_flow`、`g_seal`、`p_seal`、`outside_reference_fraction`、`normalized_location_shift` |
| `target.parquet` | `date`、`target`、`target_end`、`label_end_time` |

代码只读取开发输入目录中的这三个文件。调用方负责为每个日期验证当时可见的数据和时间戳。标签是已扣执行成本的金额差除以事先确定的名义机会金额。合法未成交按现金路径登记，缺失和未成熟标签保留空值。

先按 [README](../README.md) 配置授权 HTTPS 端点、沙箱和文本模型。使用项目既有依赖锁定文件。

```bash
python -m coalpha.routing_campaign \
  --development .local/development \
  --checkpoint .local/routing-campaign \
  --scope my-factor-study --reference-amount 100000 --batch 1
```

续跑使用原命令、原输入哈希、同一个 checkpoint 和同一批号。每个已验证回复、收到的提案、尝试、审查和完成批独立落盘。网关报错时先审计已成功返回的同代提案，再退出并保存阻塞。关闭一个批次后由调用方进行冻结和确认，下一批在原目录递增 `--batch`。检查点和原始 API 回执放在本机 `.local` 下。

当前公开检查点位于 [阶段产物](../factors/routing_campaign_v2/README.md)。它保留技术失败和可发布候选源码。开发反馈从匿名双配置的成熟交易配对计算，脱敏调用清单保留模型、用量和回执哈希。
