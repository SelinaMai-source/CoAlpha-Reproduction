# 因子挖掘数据接口

目前可运行的中国股票数据使用授权 Hermes 历史指数成分与基准日线，以及 ZyQuant 2.0.10 冻结快照的个股后复权日线及停牌状态。CSI300 和 CSI500 使用各自的历史成分生效区间，移除日起退出。原始抽取、快照、交易日历及导出文件都留有哈希。公告和修订的首次可知时间仍待验证。[来源与覆盖](data_sources.md)

| 数据 | 键 | 字段和规则 |
|---|---|---|
| Qlib 输入 | 交易日和证券 | 后复权开、高、低、收和复权成交量，停牌状态与历史成分区间独立保存 |
| 本地 `bars.parquet` | `date`、`instrument_id` | `open`、`high`、`low`、`close`、`volume`、`factor`、`member`、`paused`、`quote_missing` |
| 因子输入 | `date`、`instrument_id` | 当前搜索允许 OHLCV，按日期及证券排序。代码可读字段由每个因子的 `fields` 声明 |
| 标签 | `date`、`instrument_id` | `target = open[D+1+h] / open[D+1] - 1`，另有 `matured_at` 和 `valid`。h 取 10 或 30 个交易日 |

日期按交易所日历使用本地交易日。日线字段以收盘后可用计。停牌和缺开盘价使对应入场或退出标签无效，样本在退出开盘后成熟。因子计算只读取声明的行情列，评估阶段按键合并已成熟标签。真实导出分开统计已知停牌与未知报价。[覆盖实测](../results/causal_input_audit.json)

将自己的授权 Qlib provider 准备成含 `calendars/day.txt`、历史 `instruments` 和行情 `features` 的目录，再注册供挖掘使用。

```bash
.venv/bin/python -m coalpha prepare-data --profile deepseek_reproduction --dataset CSI300 --provider /path/to/provider --source 'Provider name, dataset version and coverage'
.venv/bin/python -m coalpha mine --profile deepseek_reproduction --dataset CSI300 --horizon 10 --run-id csi300-factor-mining
```

准备产物写入 `.local/data/<profile>/<dataset>/`，包含行情、交易日历、开发切片和 `manifest.json`。第三方同行可以从同一接口接入自己的授权数据。GitHub 公开数据口径、候选定义、验证状态和可公开的聚合结果。
