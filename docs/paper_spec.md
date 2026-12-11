# ACL 2026 CogAlpha 复现规格

主来源是 ACL 正式 PDF。arXiv v4 供检索和差异核对。配置、矩阵和报告使用固定来源哈希。作者公开仓库提供提示词、LICENSE 与 NOTICE，运行器由本项目实现。 [ACL 论文](https://aclanthology.org/2026.acl-long.538.pdf) · [arXiv v4](https://arxiv.org/html/2511.18850v4) · [提示词](https://github.com/OpenFinMind/CogAlpha_Prompt/tree/69387e2e227b031d7a76c1f7533a1c874efa96f1)

| 来源 | 明确配置 | 实现和验证 | 分类 |
|---|---|---|---|
| §3.1、附录 A.1、表 2 | OHLCV，七层 21 个任务 agent。Herding 归第 VII 层 | `prompts.AGENTS` 和提示词版本测试 | paper_specified |
| §3.2–3.3、附录 A.2–A.3 | 五种改写，代码检查、修复、逻辑评审及改进，再验证数值和时序 | `search.Search`、`factor.Sandbox` 和负向执行测试 | paper_specified |
| §3.4、附录 A.4、B.3 | 日截面 Pearson 和 Spearman、均值比标准差、MI。五项均达到相应分位数和下限。CSI300 一般阈值为 .005/.005/.05/.05/.02，精英为 .01/.01/.1/.1/.02。S&P 500 的 MI 下限均为 .012 | `fitness` 手工小例子和冻结指标 | paper_specified |
| §3.5–3.6、§4.1、附录 B.4、B.8 | 合格与薄弱样例反馈。突变、交叉、交叉后突变。初池 80、父池 32、子池满额 96。24 代、子周期 8。每两代注入，保留两名精英，NaN 比例上限 30% | `search.Search` 代际状态和请求 ledger | paper_specified |
| §4.1、附录 B.1 | CSI300 与 CSI500 训练 2011–2019、验证 2020、测试 2021-01-01 至 2024-12-01。S&P 500 训练 2007–2014、验证 2015、测试 2016-01-01 至 2020-12-01。HSI 与 HSCI 的训练和验证与 CSI 相同，测试止于 2025-12-01 | `configs/datasets.json`、覆盖与成员区间审计 | paper_specified |
| §4.1、附录 B.4 | 默认 gpt-oss-120b，生成与进化温度从 .7 到 1.2 按 .1 抽取，评审温度 .8，最大 4096 token。默认 LightGBM，1000 树、学习率 .0001、32 叶、深度 12、L1/L2 均 1、行列抽样 .8。Ridge alpha=10，滚动步长 126 | `llm`、`paper.model` 和滚动评估 | paper_specified |
| §4.1、附录 B.2–B.3 | Qlib Top50/Drop5，开盘成交，买入 5bp、卖出 15bp、每单最低 5 元。AER 为日超额收益均值乘 252，IR 用日超额波动年化 | `qlib_bridge` 与 `paper.evaluate`，用基准与成本列对账 | paper_specified |
| 表 1、3、4、5、图 3、附录 B.9 | 主实验 22 行，组件消融 5 行，超参数 8 行，跨市场与预测期 26 行，阈值 3 条策略曲线与共享基准，进化示例 5 个可核查数值记录 | `reproduction_matrix.csv` 和 `scripts/build_matrix.py`，逐运行对照来源值 | paper_specified |
| 附录 B.4 | 平台早停阈值 .001。窗口、初始座次、方向及滚动窗等未公开部分在运行前冻结 | [实现假设](paper_assumptions.md) | implementation_assumption |
| 本项目 | 参考和替代模型配置、API 费用账本、隔离执行、因子注册和检查点 | 日志、快照、run_id、框架 SHA | project_extension |

论文市场数据来自 Qlib（中、美）及 Yahoo Finance（港）。开盘标签、指数成员的历史生效区间、退市、停牌、回看、缺失和复权逐来源核实。矩阵的 `paper_*` 数值均为引用。图 3 公布的是曲线，缺少精确净值序列。
