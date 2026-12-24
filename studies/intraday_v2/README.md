# 分钟微观结构研究 · 第二版

**冻结 1 个因子。** 七层共 14 个智能体按每个 4 个名额提出候选。56 个名额含失败和被拒绝的提案。修复记录单独留痕。共有 43 份提案通过代码审核、经济机制审核、时序截断、扰动测试和局部去重，其中 13 份训练期实测方向与声明一致，比例 30.23%。

[研究协议](protocol.json) · [数据字典](schema.json) · [数据核对](evidence/source_audit.json) · [逐项筛选](evidence/funnel.csv) · [分数](evidence/scores.json) · [冻结定义](evidence/library.json) · [只读导出清单](evidence/development_export.json)

## 分析样本

2018 年初至 2023 年底，共 97,270 个收盘触及涨停的证券日，包含连续触及的日期。覆盖 4,862 只证券和 1,457 个交易日，来自 23,345,190 条分钟记录。另有 15 个证券日缺分钟记录，未插补。分钟合计量、额各有 12 个证券日与日线偏差超过 0.1%，7 个收盘价相差超过半个价格档位，均保留原值。历史快照无法完全还原当时的发布与修订版本。

目标为次日复权开盘买入、后日复权收盘卖出的净收益，每侧 5 个基点。停牌、无量、次日开高低收均封涨停和标签未到期的样本不计入评估。可评价样本为 87,875 个。信号仅取当天收盘前已完成的统计。2018–2021 年训练和 2022–2023 年验证各自截断标签，训练末 181 条和验证末 143 条未成熟标签留空。时间边界与可交易性只用于评价。

## 方向和头部检验

定义提交前声明原始因子方向。原始日均 RankIC 与声明相反就停止该因子评价，不允许事后反向。两段均要求正向化 RankIC 为正、头部两两胜率严格高于 50%、覆盖率和日期覆盖率各不低于 70%。每日按因子排序取前五名，排除收益相等的对，分数相同计半胜，最后对日期等权。通过后按训练期四项百分位均分降序，逐一要求与已选列的日均 Spearman 绝对值小于 0.60。最多保留十个。

| 最终状态 | 数量 |
|---|---:|
| SIGN_CONTRADICTION | 30 |
| direction | 1 |
| frozen | 1 |
| head_pairs_train | 9 |
| head_pairs_validation | 2 |

## 冻结因子

表中为未调整方向的 RankIC。导出值已乘以声明方向。验证期参与了入选判断，后续检验仍需要新的观察期。

| 导出标识 | 智能体 | 声明方向 | 训练 RankIC | 验证 RankIC | 训练头部胜率 | 验证头部胜率 |
|---|---|---:|---:|---:|---:|---:|
| 28e765d34455ebe7 | tail_risk | +1 | +0.00080 | +0.01460 | 50.59% | 52.60% |

## 人工复核与解释边界

[三组固定输入核对](evidence/semantic_check.json)针对定义摘要以 601e5af5 开头的提案。给定触板后成交占比，增强上涨分钟成交的不对称性，得分由 0.1667 降为 0.1250。再将触板后成交占比从 20% 增至 22%，得分回升到 0.1375，仍低于起点。代码以不对称性调整分母。原注释中较强上涨流量与承接同时增强的叙述不能作为单调关系来解释。

两项自动审核均给出通过，预声明的整体收益方向也与统计结果一致。为避免观察结果后改动筛选契约，保留原函数、原注释和机器入选记录，仅作研究性复核。人工检查对联合机制持保留意见，不将自动通过视作机制得到证实。

## 调用核对

使用 deepseek-v4.1-flash，最多 300 次尝试。本次已记录 164 次尝试，163 次有效回复。详见[账本聚合](evidence/lock.json)和[网关计量差额](evidence/meter.json)。网关单位为美元，actual_cost 增量 81.50，account_cost 增量 0.13424628。一次中断未交付有效回复，传输状态已核销。仅保存研究相关汇总，不含凭据、账户余额、原始行情或逐行数据。

## 复核方法

使用 [micro_panel.py](../../src/coalpha/micro_panel.py) 的 build 和 write 将授权日线、分钟分区生成的开发面板写入 .local/micro_v2。先核对日期边界。以下生成命令需要独立的计费授权，评分及导出只使用本地回执。导出目录必须尚未创建。

~~~sh
python -m studies.intraday_v2.mine --max-attempts 300
python -m studies.intraday_v2.evaluate --freeze
python -m studies.intraday_v2.evaluate --export "$EXPORT_DIR"
~~~

## 冻结后的无标签回放

[回放核对](evidence/replay.json) · [回放入口](replay.py)

冻结函数和筛选结果后，按日期重建 21 列基础字段。回放期间为 2018-01-02 至 2026-07-24，共 149,271 行。截至 2023 年末的 97,270 行因子值与开发导出逐值一致。后续日期仅生成因子值，不构造标签，也不计算收益或用于重新筛选。只读导出包含 `date`、`instrument_id`、`value` 三列，文件摘要见清单。

将 DAILY 指向基础日线，EARLY 和 LATE 指向分钟分区，FULL_EXPORT 指向新的导出目录。

~~~sh
python -m studies.intraday_v2.replay --daily "$DAILY" --minutes "$EARLY" "$LATE" --output .local/micro_v2/replay.parquet
python -m studies.intraday_v2.evaluate --replay .local/micro_v2/replay.parquet --export "$FULL_EXPORT"
~~~
