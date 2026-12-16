# 表 1 比较器协议

[正式论文 §4.2](https://aclanthology.org/2026.acl-long.538.pdf) · [方法注册表](../configs/comparators.json) · [逐行矩阵](../results/whole_paper_experiment_status.csv)

| 方法 | 本仓库接入 | 具体条件 |
|---|---|---|
| 传统回归、树模型、CPU 深度模型 | 矩阵分别调用各估计器，滚动窗口与成熟标签规则共用，保存预测和 Qlib 账本身份。 | 论文未给完整基线训练配置和权重，当前 CPU 实现按替代条件标记。 |
| Alpha158、Alpha360 | 调用 Qlib 官方对应特征加载器和固定 120 树 LightGBM，校验 provider 后撮合。 | 同样依赖版本可核的行情、历史成分和基准。 |
| 六个独立 LLM | 按模型加载独立授权端点。共用股票和时点合同，单角色生成、双审并执行，关闭多样指导、适应反馈和演化，从开发期选最多 20 个因子，以 LightGBM 与 Qlib 评估。 | 当前缺对应模型授权和定价。单角色、候选数与审核是本仓库冻结的比较协议。原作者未公开该行完整方法、超参和模型快照。 |
| AutoAlpha（Kou 等） | 固定 [官方应用 ebcb5ed](https://github.com/kouzhizhuo/Automate-Strategy-Finding-with-LLM-in-Quant-investment/tree/ebcb5ed44a71664316c99b021026358a44aef38d) 的 main.py；代码调用 rqdatac / rqfactor。统一入口接受带源身份的官方滚动预测并运行同口径 Qlib。 | 原作者用于表 1 的 20 个因子、完整配方、同窗 CSI300 输入和输出未公开。官方应用提供的其他市场示例条件单独处理。 [Kou 等论文](https://arxiv.org/abs/2409.06289) |
| AlphaAgent | 固定 [作者 legacy-main 1da96e9](https://github.com/RndmVariableQ/AlphaAgent/tree/1da96e94a06a925c3997899f1848899440585efe) 的 alphaagent mine / backtest，入口分别为 factor_mining.py 和 factor_backtest.py。统一入口接受同源官方滚动预测。 | 需要运行独立的 Python 3.10、Qlib 和经授权 LLM，清理该独立环境的旧缓存后使用同一日期、成员与数据哈希。目前暂无同源训练运行和预测。 |

六种独立 LLM 可在私有环境按注册表的前缀填写 BASE_URL、API_KEY、MODEL、INPUT_CNY_PER_M、CACHE_CNY_PER_M 和 OUTPUT_CNY_PER_M。请求由同一账本记录，启用明确价格和预算。不要提交实际端点配置。

两种第三方工具的算法在各自固定版本环境运行。本仓库的适配层验证其结果文件，不会在本仓库虚拟环境中启动第三方训练进程。生成后将预测安装到 `.local/official-comparators/<model>/<dataset>/<horizon>/predictions.parquet`。文件采用日期、标的和浮点分数三列，字段名为 date、instrument_id、score。旁侧 `receipt.json` 包含：

- profile 等于 OFFICIAL_METHOD_OUTPUT，填实际 upstream_commit、dataset、horizon。
- dataset_sha256 和 provider_identity 对应准备阶段的 manifest；prediction_sha256 对应实际 Parquet。
- workflow 填实际运行命令、配置和模型/环境版本；folds 为预测折，各折记录 last_mature_label 和 first_prediction；pool_size 如已知填实际数量。

输入需按当日成员和合法报价筛选。一旦历史价格、成员、日历、开盘或基准不同，须重新生成匹配产物。矩阵分别用 T1-14 和 T1-15 进入验证及共同账户。

### 固定版本的独立进程

`scripts/official_process.py` 从注册表解析固定版本和入口，在 `.local/external/<方法名>` 检查已检出的 Git 提交、受跟踪文件、源码语法和独立解释器的关键依赖。默认仅预检。下面的命令可分别验证两个环境。

```bash
python scripts/official_process.py AutoAlpha --python .local/qlib-env/bin/python
python scripts/official_process.py AlphaAgent --python .local/qlib-env/bin/python
```

实际执行使用独立环境，追加 `--execute --private-config .local/<方法名>.json`，配置需含 method、upstream_commit、environment 字典和可选 timeout_seconds。环境变量只来自该私有配置与最小运行环境。只有获授权的服务及预算适用于该进程，上游请求不会进入本仓库模型账本。本轮仅做了两次离线预检。预检只覆盖部分直接依赖，不验证许可证、模型权限或输入数据。AutoAlpha 的 main.py 分析内置公式，AlphaAgent 的挖掘入口使用一个步骤。退出码不能证明论文结果已复现。两者的预测导出、输入同源验证与统一账户仍执行上面的协议。
