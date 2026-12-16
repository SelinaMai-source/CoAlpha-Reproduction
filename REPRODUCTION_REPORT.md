# CogAlpha 论文复现与执行证据

最新执行见 [2026-12-16 复核](results/diagnostics/README.md)。下表保留此前版本结果，不能作为新版已成功复现的证据。

历史矩阵 whole-paper-v3-20261213，父运行 acl-v1。

[逐项验收](docs/paper_audit_full.csv) · [本轮矩阵](results/whole_paper_experiment_status.csv) · [历史账本](results/experiment_status.csv) · [假设与恢复条件](docs/paper_assumptions.md)

逐项验收 107 条。 VERIFIED 80，ASSUMPTION 13，BLOCKED_EXTERNAL 9，PUBLIC_INFORMATION_INCOMPLETE 4，NOT_IMPLEMENTED 1。

## 实际运行

- 工程验证框架提交 9cc5367db156cc1cd139440a185de2e48a61a309。本地测试 52 passed in 59.22s。矩阵实际运行版本 d72babb8b6df9fe36a26d5f78b13be89d4ae47f9。 [验证记录](results/whole_paper_framework.json)
- 授权真实行情诊断 COMPLETE。公式和对照 7 条，股票 60 只，预测 8053 条，Qlib 账户 221 个交易日。Listing 6 需要三个未发布中间因子。作者原始演化记录也未发布。 [诊断回执](results/paper_examples_actual.json)
- 真实在线验证 LIVE_VALIDATION_BLOCKED。实际新增请求 0，候选 0。当前条件 API_RECONCILIATION_REQUIRED。网关只读用量接口返回密钥累计账单。本地待对账 10 笔，逐笔归因仍需服务商回执。 [在线回执](results/whole_paper_live_validation.json)
- 本轮论文原条件正式完整结果 0 项，授权替代条件完整结果 22 项。历史完整记录 22 项（comparator 22）。

| Profile | 类别 | 已完成 | 预测完成且账户阻塞 | 外部阻塞 | 公开信息不足 | 未实现 | 未运行 | 其他 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| paper_reference | ablation | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| paper_reference | comparator | 0 | 0 | 39 | 0 | 0 | 0 | 0 |
| paper_reference | fitness_threshold | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| paper_reference | generalization | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| paper_reference | illustration | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| paper_reference | main | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| paper_reference | sensitivity | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| deepseek_reproduction | ablation | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| deepseek_reproduction | comparator | 22 | 0 | 16 | 1 | 0 | 0 | 0 |
| deepseek_reproduction | fitness_threshold | 0 | 0 | 3 | 0 | 0 | 0 | 0 |
| deepseek_reproduction | generalization | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| deepseek_reproduction | illustration | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| deepseek_reproduction | main | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| deepseek_reproduction | sensitivity | 0 | 0 | 8 | 0 | 0 | 0 | 0 |

已尝试条目的状态、运行回执哈希和条件写入矩阵。论文公布值与实测值分列，同条件差值只在参考条件得到验证时计算。缺少运行回执的条目保留 NOT_RUN。

## 恢复

补齐对账、价格和各 profile 的数据与模型条件后，在当前验证版本延续正式复现。本轮矩阵按记录的矩阵框架 SHA 保留。原作者未公开的运行材料见验收表。

```bash
PYTHONPATH=src .venv/bin/python -m coalpha doctor --gateway-usage
PYTHONPATH=src .venv/bin/python -m coalpha validate-live --run-id whole-paper-live-20261213 --parent-run-id public-pilot-contract-20261211
PYTHONPATH=src .venv/bin/python -m coalpha resume --profile paper_reference --run-id whole-paper-followup-20261213 --parent-run-id whole-paper-v3-20261213 --experiment T1-22
PYTHONPATH=src .venv/bin/python -m coalpha resume --profile deepseek_reproduction --run-id whole-paper-followup-20261213 --parent-run-id whole-paper-v3-20261213 --experiment T1-22
```

[ACL 正文与附录](https://aclanthology.org/2026.acl-long.538.pdf) · [作者模板固定版本](https://github.com/OpenFinMind/CogAlpha_Prompt/tree/69387e2e227b031d7a76c1f7533a1c874efa96f1)。
