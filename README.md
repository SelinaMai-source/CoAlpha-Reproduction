# 日频因子研究档案 V3

[因子目录](factors.json) 包含 67 个单证券日频定义。[清单](archive-manifest.json) 绑定源代码、定义状态和主框架版本。

- 66 个 ANALYST_HYPOTHESIS 是独立构造的研究假设，涵盖价格区间、带符号四阶矩、换手集中度、振幅、趋势、流动性与冲击。没有为这些定义声明模型审核或收益有效性。
- exhaustion_d 为网关返回 deepseek-v4-pro 的一项初始候选。通过双重审核和父代筛选，未升为精英。[独立证据](parent-evidence.json) 包含双重审核、训练期方向、样本外诊断及中止原因。初始方向取负，测试期 Rank IC 为 −0.00505。没有经过验证的演化子代。

## 数据接口

每个证券按日期升序，索引为 date 和 instrument_id，scope_member 标识当天是否属于评价截面。只使用已知的日终信息。输入保留有效交易记录，剔除停牌以及无成交的记录。缺失保留为空，不能通过后续观测回填。window 以观察记录计，包含滞后。

| 字段 | 约定 |
|---|---|
| open, high, low, close | 同单位日线开高低收。与价格限制及成交额合用时必须使用未复权价 |
| pre_close | 与当日原始价格可比的行情参考前收 |
| limit_up, limit_down | 交易所当日实际上下限，缺失、倒置、无效区间不参与区间位置计算 |
| volume, amount | 股、人民币元，成交额除以成交量得到每股成交均价 |
| turnover_rate | 当日已可得的供应商换手率，小数比例，禁止用成交量代替 |

d 版包含当日，pre 与 pN 版截至前一有效记录。LPI 对合法区间内的位置做带符号四次变换并取相反数，20 条记录至少需要 10 条有效区间。Signed4 使用同窗口和同一有效掩码。TSC 为最大日换手除以均值的相反数，HHI 为每日换手占比平方和。两组指标用于检验相似排序能否带来额外信息。

在主框架提交 1401ce7 的工作目录中运行以下命令。诊断计算返回公式原值，模型的训练方向另存于证据文件。档案不包含行情、账户持仓、密钥或运行环境。

```bash
python -m coalpha verify-archive --archive ../archive-factor-v3
python -m coalpha compute-archive --archive ../archive-factor-v3 --factor-id exhaustion_d --diagnostic --inputs sample.parquet --output scores.parquet
```
