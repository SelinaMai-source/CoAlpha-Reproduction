# CogAlpha 复现与实际运行报告

ACL 规格已拆为 69 项。运行清单对每个 profile 保存论文引用值、实际值、差异及阻塞原因。框架包含全部 21 个生成入口、提示词改写与评审、候选及血缘记录、受限数值执行、进化与断点、日截面指标、滚动模型和 Qlib 回测。

[逐行实验状态](results/experiment_status.csv) · [方法与假设](docs/paper_assumptions.md) · [论文正式 PDF](https://aclanthology.org/2026.acl-long.538.pdf)

## 实际运行

- 原论文条件下完成的实验为 0 项。原始数据版本、gpt-oss-120b 算力与比较器及进化档案缺口见逐行清单。
- 替代数据上实际完成 22 项滚动预测及 Qlib 账户。使用授权 Hermes 的历史 CSI 成分和基准行情、ZyQuant 快照及独立 CPU 模型配置。历史生效区间可追溯，完整公告和修订的 PIT 证据未取得。
- 真实快照贯通使用论文示例公式，覆盖 60 只股票、750 个交易日、43,779 个因子值。隔离计算、时序探针与两个滚动预测器用时 10.78 秒。
- 论文复现账本记录 30 次请求尝试，成功返回 23 次，其中 23 次尚无经核验的人民币费用。当前本地金额上限关闭。单独的纯文本探测确认实际响应模型为 `deepseek-v4-pro`。
- 搜索检查点 `acl-v1-search-23f1a9b0e8315be4817c` 状态 `API_RECONCILIATION_REQUIRED`，已保留因子 0 个。记录的中断原因是 No verifiable response or billing metadata。
- 搜索检查点 `acl-v1-search-4ada393f271017979cfc` 状态 `BLOCKED_API`，已保留因子 0 个。记录的中断原因是 Chat endpoint returned HTTP 502 (upstream_error)。
- 搜索检查点 `acl-v1-search-793885d08d309910e14d` 状态 `BLOCKED_API`，已保留因子 0 个。记录的中断原因是 Chat endpoint returned HTTP 429 (request_rejected)。
- 搜索检查点 `acl-v1-search-bd3ce6ed10e26711bd5c` 状态 `BLOCKED_API`，已保留因子 0 个。记录的中断原因是 Chat endpoint returned HTTP 502。

[数据证据](docs/data_sources.md) · [账户与预算](results/environment_and_usage.json) · [快照运行指标](results/snapshot_smoke.json)

| 状态 | 替代数据与 DeepSeek 矩阵行 |
|---|---:|
| COMPLETE | 22 |
| API_RECONCILIATION_REQUIRED | 1 |
| BLOCKED_API | 1 |
| BLOCKED_ARTIFACT | 5 |
| BLOCKED_COMPARATOR | 8 |
| BLOCKED_DATA | 9 |
| NOT_RUN | 23 |

## 已完成对照

| 实验 | 数据 | 预测期 | 方法 | RankIC | AER | IR |
|---|---|---:|---|---:|---:|---:|
| T1-01 | CSI300 | 10 | Linear | 0.00089 | -5.93% | -0.880 |
| T1-02 | CSI300 | 10 | MLP | -0.03434 | -8.21% | -1.156 |
| T1-03 | CSI300 | 10 | RandomForest | -0.00665 | -0.03% | -0.006 |
| T1-04 | CSI300 | 10 | LightGBM | -0.00690 | 0.10% | 0.017 |
| T1-05 | CSI300 | 10 | XGBoost | -0.00229 | -1.14% | -0.195 |
| T1-06 | CSI300 | 10 | CatBoost | -0.00192 | -3.61% | -0.629 |
| T1-07 | CSI300 | 10 | Adaboost | 0.04449 | 14.02% | 1.083 |
| T1-08 | CSI300 | 10 | Transformer | 0.00368 | -0.00% | -0.000 |
| T1-09 | CSI300 | 10 | GRU | -0.03053 | -4.70% | -0.582 |
| T1-10 | CSI300 | 10 | LSTM | 0.00812 | -1.57% | -0.225 |
| T1-11 | CSI300 | 10 | CNN | -0.02692 | -1.29% | -0.198 |
| T1-12 | CSI300 | 10 | Alpha158 | 0.04002 | 13.98% | 1.428 |
| T1-13 | CSI300 | 10 | Alpha360 | 0.01123 | 11.82% | 1.146 |
| T5-01 | CSI300 | 10 | CNN | -0.02692 | -1.29% | -0.198 |
| T5-02 | CSI300 | 10 | Linear | 0.00089 | -5.93% | -0.880 |
| T5-03 | CSI300 | 10 | XGBoost | -0.00229 | -1.14% | -0.195 |
| T5-06 | CSI300 | 30 | CNN | -0.04978 | -2.66% | -0.366 |
| T5-07 | CSI300 | 30 | Linear | 0.00160 | -3.99% | -0.629 |
| T5-08 | CSI300 | 30 | XGBoost | 0.00371 | -2.16% | -0.389 |
| T5-11 | CSI500 | 10 | CNN | 0.02349 | 2.43% | 0.305 |
| T5-12 | CSI500 | 10 | Linear | 0.02523 | 5.70% | 0.592 |
| T5-13 | CSI500 | 10 | XGBoost | 0.02182 | -0.00% | -0.001 |

AER 与 IR 来自本机 Qlib 的基准及成本调整日收益。逐行清单使用不同列保存论文引用与本地结果。

## 数据与续跑

[数据接口](docs/data_interface.md)

把授权端点、模型和计费设置保存在服务器本地配置中。通过网关核账后，保留同一运行 ID 续跑。

```bash
.venv/bin/python -m coalpha doctor --gateway-usage
.venv/bin/python -m coalpha resume --profile deepseek_reproduction --run-id acl-v1 --experiment all
```

因子计算与覆盖监控见 README。
