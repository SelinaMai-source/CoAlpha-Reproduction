# 框架和因子档案

框架、通用适配器、依赖、论文配置、验证工具和复现状态集中在 `main`。因子分支只增加自己的公式、证据、失败记录和归档说明。档案清单给出原始归档提交、能证实的生成版本、验证版本和当前读取框架。未知的生成版本保持 `UNKNOWN`。

[迁移前后提交和证据哈希](../results/archive_migration_manifest.json)记录两个远端档案的原始候选、状态和真实数据复算。

## 用固定框架读取和计算

```bash
git worktree add --detach ./factor-archive origin/因子_v2
FRAMEWORK_COMMIT=$(python -c 'import json; print(json.load(open("factor-archive/archive-manifest.json"))["archive_reader_framework_commit"])')
git worktree add --detach ./fixed-framework "$FRAMEWORK_COMMIT"
cd fixed-framework
python -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
PYTHONPATH=src .venv/bin/python -m coalpha verify-archive --archive ../factor-archive
```

复算需要授权数据及 [README](../README.md) 中的 Bubblewrap 运行环境。命令输出会给出实际导入模块的路径和指纹。股票输入使用 `date, instrument_id` 与公式声明字段，日期级输入用 `date` 与该公式声明字段。

```bash
PYTHONPATH=src .venv/bin/python -m coalpha compute-archive \
  --archive ../factor-archive --factor-id b00001-g0-0-0-0 \
  --inputs /path/to/authorized-develop-state.parquet \
  --output .local/diagnostic-values.parquet --diagnostic
```

历史档案计算执行源码哈希、AST、数值和时点检查。结果标为逻辑证据未补齐的诊断计算。它不能代替独立审核、研究资格和交易采用。档案文件原始 SHA-256 由 `verify-archive` 检查。

## 保存新的候选

公开候选应先经过字段筛选及敏感信息审查，再连同任务合同指纹、父代、审核和回执引用输出到相应因子分支。保留原始失败状态。为新研究记录实际生成 commit，为档案清单固定读取 commit。框架变更只进入 `main`。各分支分别正常提交推进。

完整实验用 `reproduce` 或 `resume`。旧版本 run 用原提交只读查看，修复后从新 ID 开始，并通过 `--parent-run-id` 关联。详见 [复现报告](../REPRODUCTION_REPORT.md)。

## 档案准入

只收录本框架模型生成、修复或演化过程中有原始记录的定义。来源不明、研究者手工设计和其他系统产物不进入因子档案。生成来源、是否通过双审、父代资格、精英和最终入池为不同字段。历史失败保留失败标签。来源标签本身不能证明通过审核。

第三档案仅保留一个通过双审的初始父代。调用 replay-reviewed 要求分支中的证据逐项匹配主仓独立存档、两个审核绑定、完整定义和数据指纹。查验完成后只允许单独诊断。每个分支的清单均固定了读取框架。
