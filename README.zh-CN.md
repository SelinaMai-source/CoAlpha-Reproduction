# CogAlpha 中文运行指南

[分钟微观结构研究第二版 · 预声明方向与分段验证](studies/intraday_v2/README.md)

[项目首页](README.md) · [轻量搜索实测与验证](studies/panel-live-v1/README.md) · [最新复核和复现边界](results/diagnostics/README.md) · [给作者的核对清单](docs/AUTHOR_REVIEW.md)

首次查看可先用 make demo 检查离线流程，再用 make readiness 核对数据指纹与本地配置。完整搜索会消耗大量模型请求。后文的在线命令仅供明确授权后使用。

CogAlpha ACL 2026 因子挖掘与复现框架，提供固定数据口径、受限因子执行、搜索检查点和实验记录。 [数据接口](docs/data_interface.md) · [论文规格](docs/paper_spec.md) · [逐行矩阵](docs/reproduction_matrix.csv) · [实际结果](REPRODUCTION_REPORT.md)

框架维护和档案固定版本用法见 [分支说明](docs/BRANCHES.md)，日期级研究另见 [适配说明](docs/ROUTING_CAMPAIGN.md)。

实际生成的候选与验证状态存放在 [因子_v1](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/%E5%9B%A0%E5%AD%90_v1/factors)。

本轮报告包括 [论文逐项验收](docs/paper_audit_full.csv)、[矩阵与实时报表](REPRODUCTION_REPORT.md)、[数据接口](docs/data_interface.md) 和 [比较器协议](docs/comparator_protocols.md)。

[全市场日线因子库](studies/full_market/README.md) · [中文实验结果](studies/full_market/evidence/REPORT.md) · [公式与血缘](studies/full_market/evidence/frozen.json)

**训练方向审核** · 新挖掘默认开启 `enforce_expected_sign`。生成和修复必须提交经济机制及整数 `expected_sign`（1 或 -1），表示原始因子值与未来收益的预期方向。训练期原始 RankIC 反向记为 `SIGN_CONTRADICTION`，零值、缺失或非有限值记为 `SIGN_UNVERIFIED`，两者都拒绝入池。旧档保留原方向和哈希，新研究的产出单独写入 `signed-v1`。

## 轻量搜索与通用面板

`make demo-light` 在可用的 Bubblewrap 沙盒里跑一轮完整的 `gf_light`。用模拟模型与合成数据验证 16 个初始槽位、7 个初始角色、4 代演化、相关性拒绝和最终冻结。输出包含有效子代与冻结数量。宿主缺少隔离能力时 pytest 显示跳过，这种情况不能算作沙盒验收。测试生成的候选不会发布为研究结果。

| 选项 | 轻量模式 | 论文参考与完整复现配置 |
|---|---|---|
| 选择规则 | `composite_percentile` 对方向校正后的指标分别按候选排名，取百分位均值，再逐项检查下限 | `strict_all` 要求每项都达到对应分位阈值与下限 |
| 截面指标 | IC、RankIC、ICIR、RankICIR | 另含逐日 KNN 互信息 |
| 相关性 | 对开发期共同有效的标的重新排名，至少 3 个，按日等权平均 Spearman，最大绝对值大于 0.75 时拒绝 | 保留原筛选口径，配置中关闭额外相关性阈值 |
| 规模 | 6 个父代槽位，单个角色演化，每 2 代一个子周期，每 2 代注入 4 个提案，最多冻结 15 个 | 32 个父代槽位，21 个角色，24 代，目标冻结 20 个 |

轻量模式依次检查结构、公式重复、沙盒数值、历史前缀与未来扰动、相关性，再做代码与经济逻辑审核。相关性参照包括已选初始父代、当前父代、历代精英及本批已评估候选。相同批次先通过者优先。低估有限预热窗口会记录警告，前缀或未来扰动失败仍会拒绝。每条候选最多修复两次，修复后从头检查。`--no-llm-review` 可跳过双审，记录为 `LOCAL_ONLY`。生成、改写、反馈和必要的修复仍会请求模型。

### 账本与小规模实测

先在项目根目录检查历史请求和网关侧记录。第一条命令只读。确认超时请求可按传输失败归档后再执行第二条。

```bash
.venv/bin/python -m coalpha ledger reconcile --older-than-minutes 30 --mark failed --dry-run
.venv/bin/python -m coalpha ledger reconcile --older-than-minutes 30 --mark failed
```

仅核销到龄的 `unknown`，保留原请求、元数据和费用预留。缺少结束时间的旧记录按数据库及 WAL 最近修改时间保守估计。变更写入同一 SQLite 的 `reconciliation_audit`。核销不能证明网关没有扣费。仍在执行的请求、未定价账单或预算限制可能继续阻止新调用。新实测使用新运行名。旧请求不会自动重试。

以下命令复用 `deepseek_reproduction` 下已准备的 CSI300 开发期快照，检查指纹后使用本地配置的模型。每个新运行最多发起 20 次网络请求尝试，包含重试。触及上限时会保留进度，不能据此认定已跑完整轮。轻量配置允许父代、子代和精英数量不足，详细数量见运行目录的 `coverage.json`。

```bash
.venv/bin/python -m coalpha mine --profile gf_light --dataset CSI300 --horizon 10 \
  --run-id "light-$(date -u +%Y%m%dT%H%M%SZ)" --max-attempts 20
```

### 通用 Parquet

输入是唯一键 `(date, instrument_id)` 的单个 Parquet 文件。日期为无时区的交易日。参照 [示例 schema](configs/panel.example.json) 声明允许的数值字段，可使用字段名列表或带含义、单位、可见时间和历史长度的字典。模型能看到这些描述、生成代码和汇总反馈。标签、掩码、到期列与未声明列不会作为因子输入。请先确认基础列按当时可见信息构建，时序测试无法识别预先写进一列的未来数据。

- `target_col` 是小数收益率。已扣费标签使用 `cost_bps=0`，否则每条标签扣除一次指定基点。可选 `tradable_col` 接受布尔值或 0/1，缺失视为不可交易。掩码用于评分和相关性比较，保留完整历史用于滚动计算。
- `development_start` 限制评分起点，允许更早的输入预热。`development_end` 默认取文件末日。可选 `maturity_col` 声明每条标签的到期日，缺失或晚于截止日的标签排除。没有到期列时排除最后 `horizon` 个观测交易日。稀疏日历或不定持有期建议提供到期列。
- `cross_sectional` 使用四项截面指标。`use_mi=true` 时可设置 `mi_sample_dates`，按固定种子抽取日截面计算 MI，其他指标使用全部有效日期。
- `topk_event` 先按开发期条件 RankIC 定向，再计算每日等权 Top-K 净收益的均值、NDCG@K、条件 RankIC 和年度同号率。仅纳入至少 `max(3,k)` 条共同有效记录且因子、标签均有变化的日期。按标的键处理并列，NDCG 增益为收益减去当日最小收益。年度同号率按各年日均净收益与全期均值的符号一致比例计算。这些指标用于开发期筛选，不能代替样本外检验。
- 可选 `quantiles` 依次为合格和精英阈值。可选 `floors` 为两行数值，按上文对应模式的指标顺序列出，启用 MI 时追加第五项。两种模式默认分位分别为 0.65 与 0.80。

```bash
.venv/bin/python -m coalpha mine-panel --inputs .local/panel.parquet \
  --schema configs/panel.example.json --run-id panel-check --check-only
.venv/bin/python -m coalpha mine-panel --inputs .local/panel.parquet \
  --schema configs/panel.example.json --run-id panel-001 --max-attempts 20 --export-values
```

第一条命令只做本地校验。第二条会调用模型。输出固定在当前项目 `.local/panel_runs/<run-id>/` 下。`identity.json` 记录输入和配置指纹，`trials/` 保存每次提案及状态，成功冻结的源码与元数据在 `frozen.json`。指定 `--export-values` 后生成只读的 `values/<factor_id>.parquet`，每个文件只有 `date, instrument_id, value` 三列，方向已校正，保留预热期和未入选评分样本的行。摘要在 `value_hashes.json`。只通过这些只读数值文件向下游交付。

## 服务器快速开始

在仓库根目录执行。项目环境使用 Python 3.13 和 ZyQuant 2.0.10。安装 Python 依赖前先准备 TA-Lib 原生库 v0.6.4。Ubuntu x86-64 按工程工作流使用固定的原生发行包及 SHA-256。论文 Qlib 环境单独使用 Python 3.10 和 `requirements-qlib-lock.txt`。 [TA-Lib 官方发行包](https://github.com/TA-Lib/ta-lib/releases/tag/v0.6.4)

```bash
mkdir -p .local/downloads
export TMPDIR="$PWD/.local/downloads"
export PIP_CACHE_DIR="$PWD/.local/pip-cache"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m coalpha doctor
.venv/bin/python -m coalpha configure-llm
.venv/bin/python -m coalpha doctor --probe-api
```

`configure-llm` 隐藏输入并写权限 600 的 `.env.local`。已有变量优先。官方 DeepSeek 未指定型号时用授权端点的 `/models` 核实 `deepseek-flash`。`--probe-api` 发起最小纯文本验证，`--gateway-usage` 在支持该接口的网关读取此密钥的累计请求数、币种和费用。

备用地址可用 `DEEPSEEK_BACKUP_1_BASE_URL` 和 `DEEPSEEK_BACKUP_2_BASE_URL` 在本地记录。实际切换时为目标 HTTPS 端点配置它自己的授权密钥。访问能力按实时生成响应判断，第三方用量接口只用于诊断。

项目使用 Bubblewrap 和 libseccomp。可从 Ubuntu 官方仓库提取版本 0.6.1-1ubuntu0.3 至 `.local/sandbox`，SHA-256 为 `706763714e5d19fc7ab2572a6418506e3a4a5d5960e99309707b58117e6b40cb`。也支持宿主已有的 `bwrap`。运行前 `doctor` 必须显示 `VERIFIED`。宿主未启用相应命名空间时记 `BLOCKED_SANDBOX`。

```bash
curl -fSLo .local/downloads/bubblewrap.deb https://security.ubuntu.com/ubuntu/pool/main/b/bubblewrap/bubblewrap_0.6.1-1ubuntu0.3_amd64.deb
printf '%s\n' '706763714e5d19fc7ab2572a6418506e3a4a5d5960e99309707b58117e6b40cb  .local/downloads/bubblewrap.deb' | sha256sum -c -
dpkg-deb -x .local/downloads/bubblewrap.deb .local/sandbox
.venv/bin/python -m pip install uv==0.10.4
export UV_CACHE_DIR="$PWD/.local/uv-cache"
.venv/bin/uv venv --python /usr/bin/python3 .local/qlib-env
.venv/bin/uv pip sync --python .local/qlib-env/bin/python requirements-qlib-lock.txt
```

可选比较器依赖由 `requirements-comparators-lock.txt` 固定。CNN、GRU、LSTM 与 Transformer 的 CPU 比较器另用 PyTorch 2.7.1+cpu，从官方 CPU wheel 索引安装。

```bash
.venv/bin/python -m pip install -r requirements-comparators-lock.txt
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
```

## 数据、实验与续跑

论文数据安装为 Qlib provider 后，使用 `prepare-data` 采集历史成员区间、行情和哈希。当前沪深两个可用替代 provider 来自授权 Hermes 和现有 ZyQuant 快照。其成分历史有生效区间，公告与版本可知时点待逐项验证。重新构建时使用新的 provider 版本目录，并将数据来源写入清单。

```bash
.venv/bin/python scripts/prepare_hermes_cn.py /path/to/authorized/zyquant-snapshot .local/data/providers/hermes-cn-2025-04
.venv/bin/python -m coalpha prepare-data --profile deepseek_reproduction --dataset CSI300 --provider .local/data/providers/hermes-cn-2025-04 --source 'Hermes and ZyQuant historical coverage'
.venv/bin/python -m coalpha replay-paper-examples --output .local/paper-examples.json
.venv/bin/python -m coalpha report --profile deepseek_reproduction
```

`paper_reference` 通过 `COALPHA_REFERENCE_BASE_URL` 连接已存在的本地 gpt-oss-120b 服务。`COALPHA_REFERENCE_MODEL` 和 `COALPHA_REFERENCE_API_KEY` 可选。准备原条件数据时使用该 profile 的独立数据目录。公开社区数据包可用 `scripts/fetch_qlib_cn.sh` 断点下载并核对哈希，来源及数据版本差异按 manifest 记录。

`mine --profile deepseek_reproduction --run-id NAME --dataset CSI300 --horizon 10` 可独立运行挖掘。`evaluate` 使用相同参数和已冻结因子，添加 `--model Ridge` 可选择论文 Ridge 路径。预算耗尽时可以用 `--allow-partial` 明示评估已生成池。完整矩阵在 `reproduce` 和 `resume` 中处理。已冻结的运行名称、父运行和命令见 [复现报告](REPRODUCTION_REPORT.md)。

- 请求缓存与金额预算保存在 `.local/billing.sqlite3`。默认总预算 200 元，论文复现 180 元。可在 `.env.local` 配置 `COALPHA_TOTAL_BUDGET_CNY` 和 `COALPHA_PAPER_BUDGET_CNY`。
- `COALPHA_UNLIMITED_API_BUDGET=1` 停用本地金额上限，保留调用、并发、未知账单和断点记录。第三方网关缺少核验单价时，成功请求的人民币费用标记为未知。重新启用上限前，可用 `scripts/reconcile_api.py` 按网关确认的费用核账。
- `DEEPSEEK_GENERATION_MAX_TOKENS` 调整单次候选生成的输出上限，`DEEPSEEK_GENERATION_BATCH_SIZE` 调整单次请求的候选条数。修改后会形成独立的搜索检查点，实验 ID 和候选数量仍按对应配置执行。
- `DEEPSEEK_REASONING_EFFORT=none` 在兼容 DeepSeek 的网关上显式关闭思考。调用审计仅记录接口是否返回推理字段。[DeepSeek Chat Completions 规范](https://api-docs.deepseek.com/api/create-chat-completion/)
- 生成、审核、修复和反馈使用短索引，框架在本地绑定任务、候选、源码和定义哈希。生成和修复优先解析 JSON，也能读取编号函数块或完整 Python 函数。重复索引、伪造身份和截断响应会被拒绝。
- 缓存请求身份由用途、模型、授权端点、版本、提示词和运行身份确定。账本保留不明收费的请求预留。用 `.venv/bin/python scripts/reconcile_api.py` 查看请求编号和预留。运行已停止且服务商确认未计费后，可使用 `--request ID --confirmed-unbilled --confirm-run-stopped` 解除预留并继续有限重试。服务商确认已扣费时用 `--confirmed-charge-cny AMOUNT` 记录费用。核对期间仍可评估已经计算的因子。

## 维护

```bash
.venv/bin/python -m coalpha update-data --profile deepseek_reproduction --dataset CSI300 --provider .local/data/providers/hermes-cn-2025-04 --source 'Hermes and ZyQuant historical coverage'
.venv/bin/python -m coalpha compute-frozen --frozen .local/frozen_factors.json --inputs .local/features.parquet --output .local/computed
.venv/bin/python -m coalpha monitor --values .local/computed/FACTOR_ID.parquet
.venv/bin/python -m coalpha report --profile deepseek_reproduction
```

需要追加最新交易日时，指定 `update-data --through YYYY-MM-DD`。同一 provider 的后续日追加到本地视图，已经冻结的开发段文件继续用原哈希校验。冻结因子文件包含 `factor_id`、代码、机制、字段、窗口、类型、时点、AST 哈希和方向。输入 Parquet 使用日期和证券键，日期级因子只有日期键。计算、覆盖、漂移和成熟标签监控独立于 API。数据目录、账本、模型及密钥留在服务器。报告只发布可核验的派生汇总和哈希。

[2026-12-16 的模型回执与独立父代诊断](results/v3/README.md) · [日频因子档案 V3](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/%E5%9B%A0%E5%AD%90_v3)
