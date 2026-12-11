"""Build the canonical experiment manifest from ACL PDF pdftotext -layout output."""
import argparse
import csv
import json
import re
from pathlib import Path

ACL = "https://aclanthology.org/2026.acl-long.538.pdf"
ROWS = []
FIELDS = ("experiment_id", "source_url", "section", "table", "dataset", "horizon", "kind", "model",
          "implementation", "config", "validation", "tuning", "paper_ic", "paper_rankic", "paper_icir",
          "paper_rankicir", "paper_aer", "paper_ir", "status", "missing_conditions")
NUMBER = r"-?\d+\.\d{4}"


def row(eid, section, table, dataset, horizon, kind, model, tuning=None, values=(), missing=""):
    reference = dict(zip(FIELDS[12:18], values))
    ROWS.append(dict.fromkeys(FIELDS, "") | {
        "experiment_id": eid, "source_url": ACL, "section": section, "table": table, "dataset": dataset,
        "horizon": horizon, "kind": kind, "model": model,
        "implementation": "coalpha.paper.run_matrix", "config": "configs/profiles.json;configs/datasets.json",
        "validation": "Fixed split, mature labels, independent assessment",
        "tuning": json.dumps(tuning or {}, separators=(",", ":")), "status": "PAPER_SPECIFIED",
        "missing_conditions": missing,
    } | reference)


def numeric(line):
    match = re.search(r"\s+(" + NUMBER + r"(?:\s+" + NUMBER + r"){3,5})\s*$", line)
    return (line[:match.start()].strip(), match.group(1).split()) if match else None


def parse(text):
    models = ["Linear", "MLP", "RandomForest", "LightGBM", "XGBoost", "CatBoost", "Adaboost", "Transformer",
              "GRU", "LSTM", "CNN", "Alpha 158", "Alpha 360", "AutoAlpha", "AlphaAgent", "Llama3 8B",
              "Llama3 70B", "gpt-oss-20B", "gpt-oss-120B", "GPT-4.1", "o3", "CogAlpha"]
    main = text[text.index("Models                  Dataset   Horizon"):text.index("Table 1:")]
    found = [numeric(line) for line in main.splitlines() if numeric(line)]
    assert len(found) == len(models)
    for i, (model, (prefix, values)) in enumerate(zip(models, found, strict=True), 1):
        assert model in prefix
        row(f"T1-{i:02d}", "4.2", "1", "CSI300", 10, "cogalpha" if model == "CogAlpha" else "comparator",
            "LightGBM" if model == "CogAlpha" else model.replace("Alpha ", "Alpha"), values=values)
    ablation = text[text.index("  Agent_E "):text.index("Table 3:")]
    agent_start = ablation.find("  Agent_E ")
    first = re.search(r"(?m)^\s*Agent\s+(" + NUMBER + r"(?:\s+" + NUMBER + r"){5})", text)
    assert first
    groups = [first.group(1).split()] + [numeric(line)[1] for line in ablation[agent_start:].splitlines() if numeric(line)]
    assert len(groups) == 5
    for i, values in enumerate(groups):
        row(f"T3-{i+1:02d}", "4.3/B.7", "3", "CSI300", 10, "cogalpha", "LightGBM",
            {"evolution": i > 0, "adaptive": i > 1, "diversified": i > 2, "hierarchy": i > 3}, values)
    for m in re.finditer(r"(?m)^\s*P(\d+)_G(\d+)_H(\d+)\s+((?:" + NUMBER + r"\s+){3}" + NUMBER + ")", text):
        p, g, h, values = m.groups()
        row(f"T4-P{p}-G{g}-H{h}", "B.8", "4", "CSI300", 10, "cogalpha", "LightGBM",
            {"parent_pool": int(p), "generations": int(g), "subcycle": int(h), "leaders": ["market_cycle"]},
            values.split())
    assert sum(r["table"] == "4" for r in ROWS) == 8
    for pair in ((65, 80), (80, 90), (85, 95)):
        row(f"F3-{pair[0]}-{pair[1]}", "4.7/B.10", "Figure 3", "CSI300", 10, "cogalpha", "LightGBM",
            {"quantiles": [v / 100 for v in pair]}, missing="Published as a curve; numeric series not released")
    cross = text[text.index("Dataset                Horizon                     Models"):text.index("Table 5:")]
    found = [(line, numeric(line)) for line in cross.splitlines() if numeric(line)]
    groups = [("CSI300", 10, 5), ("CSI300", 30, 5), ("CSI500", 10, 4),
              ("SP500", 10, 4), ("HSI", 10, 4), ("HSCI", 10, 4)]
    assert sum(n for _, _, n in groups) == len(found) == 26
    index = 0
    for dataset, horizon, n in groups:
        for _ in range(n):
            _, (name, values) = found[index]
            method = name.split()[-1]
            index += 1
            row(f"T5-{index:02d}", "4.6/B.11", "5", dataset, horizon,
                "cogalpha" if "CogAlpha" in name else "comparator", method, values=values)
    for i, (method, values) in enumerate((
        ("RAW_V1", ["0.0090", "0.0061"]), ("RAW_V3", ["0.0141", "0.0087"]),
        ("Ridge", ["0.0507", "0.0704", "0.3116", "0.4262"]),
        ("LightGBM", ["0.0491", "0.0690", "0.2717", "0.3604"]),
        ("LightGBM", ["0.0503", "0.0663", "0.3017", "0.3920"]),
    ), 1):
        row(f"B9-{i:02d}", "4.5/B.9", "Listings 1–6", "CSI300", 10, "illustration", method,
            values=values, missing="Original full run history and intermediate artifacts not released")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    parse(args.text.read_text(encoding="utf-8"))
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        table = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        table.writeheader()
        table.writerows(ROWS)


if __name__ == "__main__":
    main()
