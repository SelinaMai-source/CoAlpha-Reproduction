# CogAlpha 中文运行指南

[项目首页](README.md) · [最新复核和复现边界](results/diagnostics/README.md) · [给作者的核对清单](docs/AUTHOR_REVIEW.md)

首次查看可先用 make demo 检查离线流程，再用 make readiness 核对数据指纹与本地配置。完整搜索会消耗大量模型请求。后文的在线命令仅供明确授权后使用。

CogAlpha ACL 2026 因子挖掘与复现框架，提供固定数据口径、受限因子执行、搜索检查点和实验记录。 [数据接口](docs/data_interface.md) · [论文规格](docs/paper_spec.md) · [逐行矩阵](docs/reproduction_matrix.csv) · [实际结果](REPRODUCTION_REPORT.md)

框架维护和档案固定版本用法见 [分支说明](docs/BRANCHES.md)，日期级研究另见 [适配说明](docs/ROUTING_CAMPAIGN.md)。

实际生成的候选与验证状态存放在 [因子_v1](https://github.com/SelinaMai-source/CoAlpha-Reproduction/tree/%E5%9B%A0%E5%AD%90_v1/factors)。

本轮报告包括 [论文逐项验收](docs/paper_audit_full.csv)、[矩阵与实时报表](REPRODUCTION_REPORT.md)、[数据接口](docs/data_interface.md) 和 [比较器协议](docs/comparator_protocols.md)。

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
- 候选生成和评审使用单一 JSON 合同。框架先核验字段和结构，执行代码与逻辑评审，通过后再做沙箱数值和时间前缀检查。生成截断、评审正文缺失和本地计算失败分别记录。合同版本进入新搜索检查点。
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
