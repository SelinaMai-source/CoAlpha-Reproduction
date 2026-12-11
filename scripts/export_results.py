"""Summarize actual results and data deviations for publication."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from coalpha.state import file_hash, read, write

METRICS = {"ic": "paper_ic", "rank_ic": "paper_rankic", "icir": "paper_icir",
           "rank_icir": "paper_rankicir", "aer": "paper_aer", "ir": "paper_ir"}
PROFILES = ("paper_reference", "deepseek_reproduction")


def collect(root, run_id):
    with (root / "docs/reproduction_matrix.csv").open(encoding="utf-8") as handle:
        matrix = list(csv.DictReader(handle))
    connection_path = root / ".local/provider-audit/connection.json"
    connection = read(connection_path) if connection_path.is_file() else {}
    summary = {}
    for profile in PROFILES:
        outputs = []
        for row in matrix:
            run = root / ".local/runs" / profile / f"{run_id}-{row['experiment_id']}" / "matrix_status.json"
            state = read(run) if run.exists() else {"status": "NOT_RUN", "reason": "No completed attempt manifest"}
            connection_path = root / ".local/provider-audit/connection.json"
            if state["status"] == "BLOCKED_API_PRICING":
                if connection.get("generation") == "VERIFIED" and connection.get("local_cap_enabled") is False:
                    state = {"status": "NOT_RUN", "reason": "Pending full CogAlpha generation and evaluation"}
            result = {key: row[key] for key in ("experiment_id", "dataset", "horizon", "model", "kind", "source_url")}
            result.update({"profile": profile, "status": state["status"], "reason": state.get("reason", "")})
            actual = state.get("actual", {})
            measured = actual.get("measured", {})
            result["classification"] = actual.get("classification", "PAPER_SPECIFIED")
            result["score_sha256"] = actual.get("score_sha256")
            result["elapsed_seconds"] = actual.get("elapsed_seconds")
            if run.exists():
                result["run_manifest_sha256"] = file_hash(run)
            for key, published in METRICS.items():
                result[published] = row[published]
                result[f"actual_{key}"] = measured.get(key)
                result[f"delta_{key}"] = float(measured[key]) - float(row[published]) if (
                    measured.get(key) is not None and row[published]) else None
            outputs.append(result)
        summary[profile] = outputs
    return summary


def search_attempts(root, run_id):
    directory = root / ".local/runs/deepseek_reproduction"
    output = {}
    for folder in sorted(directory.glob(f"{run_id}-search-*")):
        state = folder / "status.json"
        if not state.is_file():
            continue
        value = read(state)
        definition = read(folder / "run_manifest.json")
        output[folder.name] = {key: value[key] for key in ("status", "reason", "candidates", "trial_states")}
        output[folder.name]["dataset"] = definition["dataset"]
        output[folder.name]["horizon"] = definition["horizon"]
        output[folder.name]["completion_token_limit"] = definition.get("generation_max_tokens", 4096)
        output[folder.name]["batch_size"] = definition.get("generation_batch_size", 6)
        output[folder.name]["reasoning_effort"] = definition.get("reasoning_effort")
        responses = Counter(read(path).get("finish_reason") or "UNSPECIFIED"
                            for path in (folder / "requests").glob("*.json"))
        output[folder.name]["verified_responses"] = dict(responses)
    return output


def narrative(root, all_rows, attempts):
    references = all_rows["paper_reference"]
    replay = all_rows["deepseek_reproduction"]
    complete = [row for row in replay if row["status"] == "COMPLETE"]
    blocked = Counter(row["status"] for row in replay if row["status"] != "COMPLETE")
    doctor_path = root / ".local/doctor.json"
    smoke_path = root / ".local/snapshot-smoke.json"
    doctor = read(doctor_path) if doctor_path.is_file() else None
    smoke = read(smoke_path) if smoke_path.is_file() else None
    connection_path = root / ".local/provider-audit/connection.json"
    connection = read(connection_path) if connection_path.is_file() else {}
    api = doctor["budget"].get("paper") if doctor else None
    smoke_summary = (
        f"- 真实快照贯通使用论文示例公式，覆盖 {smoke['instrument_count']} 只股票、"
        f"{smoke['coverage']['dates']} 个交易日、{smoke['coverage']['valid_rows']:,} 个因子值。"
        f"隔离计算、时序探针与两个滚动预测器用时 {smoke['elapsed_seconds']:.2f} 秒。"
        if smoke else "- 当前检出尚无快照贯通记录。"
    )
    usage_summary = "- 当前检出尚无 API 和预算核验记录。"
    if api:
        cap = "启用" if api.get("local_cap_enabled", True) else "关闭"
        unknown = api.get("unpriced_calls", 0)
        usage_summary = (
            f"- 论文复现账本记录 {api['calls']} 次请求尝试，成功返回 {api['states'].get('done', 0)} 次，"
            f"其中 {unknown} 次尚无经核验的人民币费用。当前本地金额上限{cap}。"
        )
    if connection.get("generation") == "VERIFIED":
        usage_summary += f"单独的纯文本探测确认实际响应模型为 `{connection['reported_model']}`。"

    def number(value, format_spec):
        return format(value, format_spec) if value is not None else "—"
    lines = [
        "# CogAlpha 复现与实际运行报告",
        "",
        "ACL 规格已拆为 69 项。运行清单对每个 profile 保存论文引用值、实际值、差异及阻塞原因。"
        "框架包含全部 21 个生成入口、提示词改写与评审、候选及血缘记录、受限数值执行、"
        "进化与断点、日截面指标、滚动模型和 Qlib 回测。",
        "",
        "[逐行实验状态](results/experiment_status.csv) · [方法与假设](docs/paper_assumptions.md) · "
        "[论文正式 PDF](https://aclanthology.org/2026.acl-long.538.pdf)",
        "",
        "## 实际运行",
        "",
        f"- 原论文条件下完成的实验为 {sum(row['status'] == 'COMPLETE' for row in references)} 项。"
        "原始数据版本、gpt-oss-120b 算力与比较器及进化档案缺口见逐行清单。",
        f"- 替代数据上实际完成 {len(complete)} 项滚动预测及 Qlib 账户。"
        "使用授权 Hermes 的历史 CSI 成分和基准行情、ZyQuant 快照及独立 CPU 模型配置。"
        "历史生效区间可追溯，完整公告和修订的 PIT 证据未取得。",
        smoke_summary,
        usage_summary,
        *[
            f"- 搜索检查点 `{name}` 状态 `{item['status']}`，已保留因子 {item['candidates']} 个。"
            + (f"记录的中断原因是 {item['reason']}。" if item['reason'] else "")
            for name, item in attempts.items()
        ],
        *(
            ["- 授权网关的模型列表已确认 `deepseek-v4-pro` 可用。模型实际生成待网关单价核验。"]
            if connection.get("catalog_authentication") == "VERIFIED"
            and connection.get("cost_validation") == "BLOCKED_API_PRICING" else []
        ),
        "",
        "[数据证据](docs/data_sources.md) · [账户与预算](results/environment_and_usage.json) · "
        "[快照运行指标](results/snapshot_smoke.json)",
        "",
        "| 状态 | 替代数据与 DeepSeek 矩阵行 |",
        "|---|---:|",
        f"| COMPLETE | {len(complete)} |",
        *[f"| {status} | {count} |" for status, count in sorted(blocked.items())],
        "",
        "## 已完成对照",
        "",
        "| 实验 | 数据 | 预测期 | 方法 | RankIC | AER | IR |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in complete:
        lines.append(f"| {row['experiment_id']} | {row['dataset']} | {row['horizon']} | {row['model']} | "
                     f"{number(row['actual_rank_ic'], '.5f')} | {number(row['actual_aer'], '.2%')} | "
                     f"{number(row['actual_ir'], '.3f')} |")
    lines += [
        "",
        "AER 与 IR 来自本机 Qlib 的基准及成本调整日收益。逐行清单使用不同列保存论文引用与本地结果。",
        "",
        "## 数据与续跑",
        "",
        "[数据接口](docs/data_interface.md)",
        "",
        "把授权端点、模型和计费设置保存在服务器本地配置中。通过网关核账后，保留同一运行 ID 续跑。",
        "",
        "```bash",
        ".venv/bin/python -m coalpha doctor --gateway-usage",
        ".venv/bin/python -m coalpha resume --profile deepseek_reproduction --run-id acl-v1 --experiment all",
        "```",
        "",
        "因子计算与覆盖监控见 README。",
    ]
    (root / "REPRODUCTION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="acl-v1")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "results"
    output.mkdir(exist_ok=True)
    all_rows = collect(root, args.run_id)
    rows = all_rows["paper_reference"] + all_rows["deepseek_reproduction"]
    with (output / "experiment_status.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for profile, values in all_rows.items():
        counts = Counter(row["status"] for row in values)
        write(output / f"{profile}_status.json", dict(counts))
    doctor = root / ".local/doctor.json"
    if doctor.is_file():
        current = read(doctor)
        public = {k: current[k] for k in (
            "python", "package_versions", "qlib_environment", "sandbox",
        ) if k in current}
        if "paper" in current.get("budget", {}):
            public["budget"] = {"paper": current["budget"]["paper"]}
        public["deepseek"] = {k: current["deepseek"][k] for k in ("status", "model") if k in current["deepseek"]}
        connection_file = root / ".local/provider-audit/connection.json"
        if connection_file.is_file():
            connection = read(connection_file)
            public["provider_connection"] = {key: connection[key] for key in (
                "catalog_authentication", "generation", "model", "reported_model", "probe_tokens",
                "reasoning_none_probe",
            ) if key in connection}
        write(output / "environment_and_usage.json", public)
    smoke = root / ".local/snapshot-smoke.json"
    if smoke.exists():
        write(output / "snapshot_smoke.json", read(smoke))
    data = {}
    for source in (root / ".local/data/deepseek_reproduction").glob("*/manifest.json"):
        meta = read(source)
        meta.pop("provider", None)
        data[meta["dataset"]] = meta
    provider = root / ".local/data/providers/hermes-cn-2025-04/provenance.json"
    if provider.exists():
        data["provider"] = read(provider)
    write(output / "data_manifest.json", data)
    attempts = search_attempts(root, args.run_id)
    write(output / "deepseek_search_attempts.json", attempts)
    narrative(root, all_rows, attempts)


if __name__ == "__main__":
    main()
