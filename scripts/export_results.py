"""Export a named matrix run without changing historical evidence."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from coalpha.state import file_hash, read, write

METRICS = {"ic": "paper_ic", "rank_ic": "paper_rankic", "icir": "paper_icir",
           "rank_icir": "paper_rankicir", "aer": "paper_aer", "ir": "paper_ir"}
PROFILES = ("paper_reference", "deepseek_reproduction")
KEYS = ("experiment_id", "section", "table", "dataset", "horizon", "model", "kind", "source_url")
STATUSES = ("COMPLETE", "PREDICTION_COMPLETE_ACCOUNT_BLOCKED", "BLOCKED_EXTERNAL",
            "PUBLIC_INFORMATION_INCOMPLETE", "NOT_IMPLEMENTED", "NOT_RUN")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect(root, run_id, parent_run_id=None):
    matrix = csv_rows(root / "docs/reproduction_matrix.csv")
    output = []
    for profile in PROFILES:
        run_dir = root / ".local/runs" / profile
        identity = run_dir / f"{run_id}-matrix" / "identity.json"
        binding = read(identity) if identity.is_file() else {}
        if binding and binding.get("parent_run_id") != parent_run_id:
            raise ValueError(f"Parent does not match the saved {profile} matrix")
        for spec in matrix:
            path = run_dir / f"{run_id}-{spec['experiment_id']}" / "matrix_status.json"
            state = read(path) if path.is_file() else {"status": "NOT_RUN", "reason": "No attempt receipt for this run"}
            if path.is_file() and not binding:
                raise ValueError(f"Missing frozen run identity for {spec['experiment_id']}")
            actual = state.get("actual", {})
            measured = actual.get("measured", {})
            status = state["status"]
            result = {key: spec[key] for key in KEYS}
            result.update({
                "profile": profile, "run_id": run_id, "parent_run_id": parent_run_id,
                "status": "BLOCKED_EXTERNAL" if status.startswith(("BLOCKED_", "API_")) else status,
                "raw_status": status, "reason": state.get("reason") or measured.get("account_reason") or "",
                "actual_classification": actual.get("classification"), "actual_model": actual.get("model"),
                "score_sha256": actual.get("score_sha256"), "dataset_sha256": actual.get("dataset_sha256"),
                "account_sha256": actual.get("account_sha256"),
                "run_manifest_sha256": file_hash(path) if path.is_file() else None,
                "matrix_identity_sha256": file_hash(identity) if binding else None,
            })
            if status=="BLOCKED_DATA_IDENTITY":
                result["status"]="BLOCKED_INTEGRITY"
            for key, paper in METRICS.items():
                value = measured.get(key)
                result[paper] = spec[paper]
                result[f"actual_{key}"] = value
                same_conditions = actual.get("classification") == "paper_specified"
                result[f"delta_{key}"] = float(value) - float(spec[paper]) if value is not None and spec[paper] and same_conditions else None
            output.append(result)
    return output


def category(row):
    if row["kind"] != "cogalpha":
        return row["kind"]
    return {"1": "main", "3": "ablation", "4": "sensitivity", "5": "generalization",
            "Figure 3": "fitness_threshold"}.get(row.get("table"), "fitness_threshold" if row["experiment_id"].startswith("F3-") else "cogalpha")


def count_by_category(rows):
    return {name: dict(Counter(r["status"] for r in rows if category(r) == name))
            for name in sorted({category(r) for r in rows})}


def report(rows, run_id, parent_run_id, examples, live, framework, audit, historical):
    table = ["| Profile | 类别 | 已完成 | 预测完成且账户阻塞 | 外部阻塞 | 公开信息不足 | 未实现 | 未运行 | 其他 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for profile in PROFILES:
        for kind, counts in count_by_category([r for r in rows if r["profile"] == profile]).items():
            other = sum(n for s,n in counts.items() if s not in STATUSES)
            table.append(f"| {profile} | {kind} | " + " | ".join(str(counts.get(s,0)) for s in STATUSES) + f" | {other} |")
    paper_count = sum(r["status"]=="COMPLETE" and r["profile"]=="paper_reference"
                      and r["actual_classification"]=="paper_specified" for r in rows)
    extended_count = sum(r["status"]=="COMPLETE" and r["actual_classification"]=="PROJECT_EXTENSION" for r in rows)
    historical_counts = Counter(category(r) for r in historical if r["status"]=="COMPLETE")
    audit_counts = Counter(r["status"] for r in audit)
    parent_flag = f" --parent-run-id {parent_run_id}" if parent_run_id else ""
    live_parent = f" --parent-run-id {live['parent_run_id']}" if live.get("parent_run_id") else ""
    gateway = framework.get("gateway_usage_readonly", {})
    recovery = framework.get("formal_followup", {})
    if recovery:
        formal_run = recovery["run_id"]
        formal_parent = f" --parent-run-id {recovery['parent_run_id']}"
    else:
        formal_run,formal_parent = run_id,parent_flag
    python = "PYTHONPATH=src .venv/bin/python"
    lines = [
        "# CogAlpha 论文复现与执行证据", "",
        f"当前矩阵 {run_id}" + (f"，父运行 {parent_run_id}。" if parent_run_id else "。"), "",
        "[逐项验收](docs/paper_audit_full.csv) · [本轮矩阵](results/whole_paper_experiment_status.csv) · "
        "[历史账本](results/experiment_status.csv) · [假设与恢复条件](docs/paper_assumptions.md)", "",
        f"逐项验收 {len(audit)} 条。 " +
        "，".join(f"{status} {audit_counts.get(status,0)}" for status in
                  ("VERIFIED","ASSUMPTION","BLOCKED_EXTERNAL","PUBLIC_INFORMATION_INCOMPLETE","NOT_IMPLEMENTED")) + "。", "",
        "## 实际运行", "",
        f"- 工程验证框架提交 {framework.get('framework_commit','未提供')}。"
        f"本地测试 {framework.get('tests_summary','未提供')}。"
        f"矩阵实际运行版本 {framework.get('matrix_framework_commit','未提供')}。 [验证记录](results/whole_paper_framework.json)",
        f"- 授权真实行情诊断 {examples.get('status','NOT_RUN')}。"
        f"公式和对照 {len(examples.get('published_formulas',[]))} 条，股票 {examples.get('stock_count','NA')} 只，"
        f"预测 {examples.get('prediction_rows','NA')} 条，Qlib 账户 {examples.get('account_days','NA')} 个交易日。"
        "Listing 6 需要三个未发布中间因子。作者原始演化记录也未发布。 [诊断回执](results/paper_examples_actual.json)",
        f"- 真实在线验证 {live.get('status','NOT_RUN')}。实际新增请求 {live.get('transport_attempts',0)}，"
        f"候选 {live.get('candidates',0)}。当前条件 {live.get('blocker','NA')}。"
        + (f"网关只读用量接口返回密钥累计账单。本地待对账 {gateway['ledger_pending_count']} 笔，"
           "逐笔归因仍需服务商回执。" if gateway.get("scope")=="key_cumulative" else "")
        + " [在线回执](results/whole_paper_live_validation.json)",
        f"- 本轮论文原条件正式完整结果 {paper_count} 项，授权替代条件完整结果 {extended_count} 项。"
        f"历史完整记录 {sum(historical_counts.values())} 项（" +
        ("，".join(f"{key} {n}" for key,n in sorted(historical_counts.items())) or "无") + "）。", "",
        *table, "",
        "已尝试条目的状态、运行回执哈希和条件写入矩阵。论文公布值与实测值分列，同条件差值只在参考条件得到验证时计算。"
        "缺少运行回执的条目保留 NOT_RUN。", "",
        "## 恢复", "",
        "补齐对账、价格和各 profile 的数据与模型条件后，在当前验证版本延续正式复现。"
        "本轮矩阵按记录的矩阵框架 SHA 保留。原作者未公开的运行材料见验收表。", "",
        chr(96)*3+"bash",
        f"{python} -m coalpha doctor --gateway-usage",
        *([f"{python} -m coalpha validate-live --run-id {live['run_id']}{live_parent}"] if live.get("run_id") else []),
        f"{python} -m coalpha resume --profile paper_reference --run-id {formal_run}{formal_parent} --experiment T1-22",
        f"{python} -m coalpha resume --profile deepseek_reproduction --run-id {formal_run}{formal_parent} --experiment T1-22",
        chr(96)*3, "",
        "[ACL 正文与附录](https://aclanthology.org/2026.acl-long.538.pdf) · "
        "[作者模板固定版本](https://github.com/OpenFinMind/CogAlpha_Prompt/tree/69387e2e227b031d7a76c1f7533a1c874efa96f1)。",
    ]
    return "\n".join(lines) + "\n"


def optional(path):
    return read(path) if path.is_file() else {}


def export(root, output, report_path, run_id, parent_run_id=None):
    for name in (run_id, parent_run_id):
        if name is not None and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name) or ".." in name):
            raise ValueError("Use a path-free run identifier")
    rows = collect(root, run_id, parent_run_id)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "whole_paper_experiment_status.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    evidence = root / "results"
    history = evidence / "experiment_status.csv"
    historical = csv_rows(history) if history.is_file() else []
    framework = optional(evidence / "whole_paper_framework.json")
    examples = optional(evidence / "paper_examples_actual.json")
    live = optional(evidence / "whole_paper_live_validation.json")
    audit = root / "docs/paper_audit_full.csv"
    write(output / "whole_paper_status.json", {
        "run_id": run_id, "parent_run_id": parent_run_id,
        "historical_matrix_sha256": file_hash(history) if history.is_file() else None,
        "profiles": {p: count_by_category([r for r in rows if r["profile"] == p]) for p in PROFILES},
    })
    report_path.write_text(report(rows, run_id, parent_run_id, examples, live, framework,
                                 csv_rows(audit) if audit.is_file() else [], historical), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--parent-run-id")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    export(args.root, args.output or args.root/"results", args.report or args.root/"REPRODUCTION_REPORT.md",
           args.run_id,args.parent_run_id)


if __name__ == "__main__":
    main()
