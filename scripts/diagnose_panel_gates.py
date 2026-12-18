"""Attribute development rejections without reranking or applying a new rule."""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from coalpha.panel_mining import destination
from coalpha.state import file_hash, freeze, read


def opportunity(frame):
    if (
        frame.date.gt(pd.Timestamp("2023-12-31")).any()
        or frame.matured_on.gt(pd.Timestamp("2023-12-31")).any()
    ):
        raise ValueError("Expected a physically truncated development file")
    rows = frame.loc[frame.eligible.eq(True) & frame.date.ge(pd.Timestamp("2018-01-01"))].copy()
    if (
        rows.empty
        or rows.isna().any().any()
        or rows.matured_on.lt(rows.date).any()
        or rows.duplicated(["date", "instrument_id"]).any()
    ):
        raise ValueError("Expected unique, mature outcomes")
    rows["safe"] = rows.forward_return.ge(-0.05)
    days = rows.groupby("date").agg(
        net=("forward_return", "mean"), safety=("safe", "mean"), events=("safe", "size")
    )

    def totals(d):
        return {
            "dates": len(d),
            "events": int(d.events.sum()),
            "net": float(d.net.mean()),
            "safety": float(d.safety.mean()),
        }

    return {
        "pooled": totals(days),
        "yearly": {str(y): totals(d) for y, d in days.groupby(days.index.year)},
    }


def reasons(trials, names, floors):
    scored = [t for t in trials if t["status"] == "EVALUATED"]

    def fails(t, k, x):
        v = t["score"][k]
        return v is None or v < x

    levels = {}
    for level, thresholds in zip(("parent", "elite"), floors, strict=True):
        pairs = list(zip(names, thresholds, strict=True))
        failures = {k: sum(fails(t, k, x) for t in scored) for k, x in pairs}
        levels[level] = {
            "fail_count": failures,
            "pass_all_floors": sum(not any(fails(t, k, x) for k, x in pairs) for t in scored),
        }
    return {
        "scored": len(scored),
        "floors_before_percentiles": levels,
        "score_ranges": {
            k: {"min": min(v, default=None), "max": max(v, default=None)}
            for k in names
            if (v := [t["score"][k] for t in scored if t["score"][k] is not None])
        },
        "all_trial_statuses": dict(Counter(t["status"] for t in trials)),
        "phases_for_unscored": dict(
            Counter(t.get("phase", "other") for t in trials if t["status"] != "EVALUATED")
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    expected = read(root / "studies/panel-live-v1/panel-input.json")["output_sha256"]
    if file_hash(a.inputs) != expected:
        raise ValueError("Source fingerprint mismatch")
    if any(
        a.output.resolve().is_relative_to(root / p)
        for p in ("docs", "results", ".local/panel_runs", ".local/data")
    ):
        parser.error("Keep derived evidence separate")
    df = pd.read_parquet(
        a.inputs, columns=["date", "instrument_id", "eligible", "matured_on", "forward_return"]
    )
    df["date"] = pd.to_datetime(df.date)
    df["matured_on"] = pd.to_datetime(df.matured_on)
    values = opportunity(df)
    report = {
        "sample": values,
        "batches": {},
        "diagnostics": {
            "negative_daily_mean": "PASS" if values["pooled"]["net"] < 0 else "FAIL"
        },
    }
    for run in a.run:
        d = destination(root, run)
        b = read(d / "identity.json")
        if b["data"]["input_sha256"] != expected:
            raise ValueError("Wrong input")
        cfg = b["config"]
        rows = read(d / "trial_ledger.json")
        summary = reasons(rows, cfg["event_metrics"], cfg["floors"])
        summary["generations_without_parents"] = sum(
            read(p).get("eligible_parent_count") == 0
            for p in (d / "generations").glob("*.json")
        )
        report["batches"][run] = summary
        if cfg["preset"] == "chip_structure_ohlcv":
            counts = summary["floors_before_percentiles"]["parent"]["fail_count"]
            report["diagnostics"]["net_more_restrictive_than_rank_ic"] = (
                "BLOCKED"
                if not summary["scored"]
                else "PASS"
                if counts["topk_net_return"] > counts["rank_ic"]
                else "FAIL"
            )
    freeze(a.output, report)


if __name__ == "__main__":
    main()
