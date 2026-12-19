"""Create a readable, offline summary from the two frozen receipts."""

import json
from collections import Counter

import numpy as np
from coalpha.state import digest, file_hash, read

from .freeze import OUT
from .mine import PLAN


def signed(factor, split, horizon=5):
    m = factor["metrics"]
    r = m[split][f"target_{horizon}"]["rank_ic"]
    return m["direction"] * r if r is not None else np.nan


def pretty(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def render(path=OUT):
    doc = read(path / "frozen.json")
    replay = read(path / "replay.json")
    if not (
        file_hash(path / "frozen.json") == replay["freeze_sha256"]
        and replay["overlap_exact"]
        and doc["protocol_hash"] == digest(PLAN)
    ):
        raise ValueError("Unverifiable release")
    fs = doc["factors"]
    c, u = doc["counts"], doc["usage"]
    if [f["id"][:16] for f in fs] != [x["id"] for x in replay["files"]]:
        raise ValueError("Export identity drift")
    scores = {
        f"{split}_{h}": float(np.nanmean([signed(f, split, h) for f in fs]))
        for h in [5, 10]
        for split in ["train", "validation"]
    }
    layers = Counter(f["layer"] for f in fs)
    summary = {
        "counts": c,
        "factor_mean_oriented_rank_ic": scores,
        "usage": u,
        **{k: doc[k] for k in ("mean_corr", "mean_abs_corr", "max_abs_corr")},
    }
    pretty(path / "summary.json", summary)
    cost = (
        "网关未提供可验证的单价或完整扣费回执，无法核算人民币支出。"
        if u["amount_cny"] is None
        else f"总费用 {u['amount_cny']:.4f} 元。"
    )
    rows = [
        "# 全市场日线因子研究",
        "",
        f"在 {c['initial_slots']} 个初始提案槽位与 {c['repairs']} 次修复提案中，有 {c['scored']} 个通过本地检查和双重模型审核，进入全市场打分。独立复核又标记了 {c['semantics_rejected']} 个公式与解释不符的候选。最终冻结 **{len(fs)} 个因子**，覆盖 {len(layers)} 个层级。",
        "",
        "因子来自真实模型提案。这次采用七层分工的定额初始搜索和受限修复，未执行多代交叉进化。结果不能用于声称完整复现论文业绩。",
        "",
        f"七层均完成提案。独立复核后有 {c['scored'] - c['semantics_rejected']} 个候选，通过综合分与跨期门槛的有 {c['screened']} 个，最终排除了 {c['screened'] - len(fs)} 个冗余或不可测的候选。冻结数低于预期下限 15 个，未放宽门槛。",
        "",
        "| 层级 | I | II | III | IV | V | VI | VII |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "|冻结数|"
        + "|".join(str(layers[k]) for k in ["I", "II", "III", "IV", "V", "VI", "VII"])
        + "|",
        "",
        "第 VI 层有三个候选进入最终去重，均未通过。模型服务在最后一批审核中连续中断，随后四次只读模型目录检查均返回 HTTP 500。未完成的三个候选均排除，缺少有效回执的请求保留为待对账状态。",
        "",
        "## 样本与筛选",
        "",
        "使用 2016 至 2023 年有上市记录的 A 股全市场日线，按当日信息排除上市未满一年、特殊处理、停牌、成交为零与一字涨跌停。已有行情历史可用于滚动窗口。部分归档可能包含后续数据修正，无法证明每一条记录当时的送达时刻。",
        "",
        "按训练期 5 日 RankIC 的符号固定方向，表中给出方向调整后的均值。每个交易日等权。2022–2023 参与同号筛选，因此是开发验证段。10 日结果只作辅助。各列均值是单因子统计，不能据此推算可交易组合回报。",
        "",
        "|开盘到开盘|2016–2021|2022–2023|",
        "|---|---:|---:|",
    ]
    for h in [5, 10]:
        rows.append(f"|{h} 日|{scores[f'train_{h}']:.5f}|{scores[f'validation_{h}']:.5f}|")
    rows += [
        "",
        "训练期按 IC、RankIC 和 RankICIR 的百分位均值排序，各层轮流入选。共同有效标的至少 30 只才计算当日 Spearman。"
        + f"入选后，两两相关系数的均值为 {doc['mean_corr']:.4f}，绝对值均值为 {doc['mean_abs_corr']:.4f}，绝对值最大为 {doc['max_abs_corr']:.4f}。",
        "",
        "## 因子清单",
        "",
        "|标识|层级|智能体|原值乘数|训练期|验证段|经济解释与局限|",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for f in sorted(fs, key=lambda x: (-x["train_score"], x["id"])):
        why = f["independent_review"]["explanation_zh"].replace("|", "｜").replace("\n", " ")
        rows.append(
            f"|{f['id'][:12]}|{f['layer']}|{f['agent']}|{f['metrics']['direction']:+d}|{signed(f, 'train'):.4f}|{signed(f, 'validation'):.4f}|{why}|"
        )
    rows += [
        "",
        "## 回放与请求审计",
        "",
        f"每个因子在无标签面板上重新计算。逐行对照 {replay['files'][0]['verified_overlap']:,} 个开发键和缺失位置，全部精确相等。导出从 2018 年首个交易日开始，到 2026 年 7 月 24 日结束。回放没有重估方向或排名门槛。",
        "",
        f"共发起 {u['attempts']} 次模型请求，其中 {u['status']['done']} 次取得可验证回执。输入 {u['tokens']['input_tokens']:,}、输出 {u['tokens']['output_tokens']:,} 个词元，统计仅含有回执的请求。{cost}",
        "",
        "完整定义、原始有符号统计、模型审核理由和输入审计见 [冻结文件](frozen.json)。[候选台账](attempts.csv) 与 [复核说明](../semantics.json) 保留了淘汰原因。",
    ]
    (path / "REPORT.md").write_text("\n".join(rows) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    render()
