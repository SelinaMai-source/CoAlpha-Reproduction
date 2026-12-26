"""Independent offline replay and corrigendum for a single frozen proposal."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import file_hash, freeze, read
from studies.masked_pro.__main__ import PLAN, panel
from studies.masked_pro.panel import KEYS, ROOT, WORK, require
from studies.masked_pro.score import evaluate, validate

KEY = "6dada59bd61fa99b8cc413cfec1f494982cffc5914c4fd6d34b683f5d17e6bb4"
DEF = "7439d288116fe752481f9bda2cc547f331c8464d85b7e68f8d93ca5e03e7d404"
SOURCE = "f7198d70dcee86933801477bd3687ca591ea87892a3ce349cf6cce31f9f1c97d"
COLUMNS = ["upper_60", "lower_60", "turnover_20", "volatility_5", "volatility_20"]
LOCAL = ROOT / ".local" / "review_6d"
HIST = ROOT / "studies" / "masked_pro" / "evidence"


def reconstruct(df):
    """Independent algebra, with the documented (omitted intercept) variant for comparison."""
    require(not df[COLUMNS].lt(0).any().any(), "Invalid rate, volatility or count")
    denom = 1 + df.turnover_20
    adjustment = df.upper_60 * df.volatility_5 / (1 + df.volatility_20)
    return (df.upper_60 - df.lower_60 + adjustment) / denom, (adjustment - df.lower_60) / denom


def original(df):
    (path,) = (WORK / "agents").glob(f"*/trials/{KEY}.json")
    row = read(path)
    spec = validate(path, row)
    require(
        row["factor_id"] == KEY
        and row["source_hash"] == SOURCE
        and row["definition_hash"] == DEF
        and spec.expected_sign == -1
        and set(spec.fields) == set(COLUMNS),
        "Proposal changed",
    )
    raw = WORK / "diagnostics" / f"{KEY}.parquet"
    require(
        file_hash(raw) == read(raw.parent / "manifest.json")["files"][raw.name],
        "Diagnostic changed",
    )
    view = df[KEYS + COLUMNS].assign(scope_member=True)
    output, checks = PanelSandbox(ROOT, workers=4).validate_values(
        spec, view, enforce_window=True
    )
    pd.testing.assert_frame_equal(output, pd.read_parquet(raw), check_exact=True)
    require(df[KEYS].equals(output[KEYS]), "Unexpected key order")
    real, documented = reconstruct(df)
    np.testing.assert_allclose(output.value, real, rtol=1e-12, atol=1e-12)
    changed = ~np.isclose(output.value, documented, rtol=1e-12, atol=1e-12, equal_nan=True)
    return output, {
        "definition_hash": DEF,
        "source_hash": SOURCE,
        "model": row["model"],
        "expected_sign": spec.expected_sign,
        "diagnostic_sha256": file_hash(raw),
        "panel_sha256": file_hash(WORK / "A.parquet"),
        "sandbox": checks,
        "description_mismatches": int(changed.sum()),
    }


def reference_inputs(db, events):
    """Expand explicit prior exchange dates instead of using the original rolling windows."""
    db.register("audit_keys", events[KEYS])
    raw = db.sql("""
        WITH cal AS (
          SELECT trade_date,row_number() OVER (ORDER BY trade_date) AS sn
          FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
        ), previous AS (
          SELECT e.date,e.instrument_id,n,prior.trade_date
          FROM audit_keys e JOIN cal c ON c.trade_date=e.date CROSS JOIN range(1,61) AS lag(n)
          JOIN cal prior ON prior.sn=c.sn-n
        ), samples AS (
          SELECT p.*,d.close,d.paused,d.limit_up,d.limit_down,
                 d.close/nullif(d.pre_close,0)-1 AS ret,
                 CASE WHEN v.available_at<=p.trade_date THEN v.turnover_rate END AS turnover
          FROM previous p JOIN daily_raw d USING(trade_date,instrument_id)
          LEFT JOIN daily_valuation v USING(trade_date,instrument_id)
        )
        SELECT date,instrument_id,count(*) AS rows_seen,count(distinct trade_date) AS days_seen,
          max(trade_date) AS last_source,
          sum((not paused AND abs(close-limit_up)<=0.005)::INT) AS upper_60,
          sum((not paused AND abs(close-limit_down)<=0.005)::INT) AS lower_60,
          avg(turnover) FILTER (WHERE n<=20) AS turnover_20,
          stddev_samp(ret) FILTER (WHERE n<=5) AS volatility_5,
          stddev_samp(ret) FILTER (WHERE n<=20) AS volatility_20
        FROM samples GROUP BY date,instrument_id
    """).df()
    require(
        raw.last_source.lt(raw.date).all() and raw.rows_seen.eq(raw.days_seen).all(),
        "Invalid source dates or duplicates",
    )
    raw.loc[raw.days_seen.ne(60), COLUMNS] = np.nan
    raw.date = pd.to_datetime(raw.date).astype("datetime64[ns]")
    return events[KEYS].merge(raw[KEYS + COLUMNS], how="left", validate="one_to_one")


def check_inputs(root, df):
    require(df.date.dt.year.between(2018, 2023).all(), "Outside the frozen interval")
    frames = []
    with duckdb.connect(config={"threads": 3}) as db:
        for year, events in df.groupby(df.date.dt.year):
            for table in ("daily_raw", "daily_valuation", "trade_calendar"):
                files = [
                    str(f)
                    for y in (year - 1, year)
                    for f in sorted((root / table / f"year={y}").rglob("*.parquet"))
                ]
                db.read_parquet(files, hive_partitioning=False).filter(
                    f"trade_date between date '{year - 1}-01-01' and date '{year}-12-31'"
                ).create_view(table, replace=True)
            frames.append(reference_inputs(db, events))
    rebuilt = df[KEYS].merge(pd.concat(frames), validate="one_to_one")
    require(rebuilt[KEYS].equals(df[KEYS]), "Reference keys changed")
    errors = (rebuilt[COLUMNS] - df[COLUMNS]).abs().max().to_dict()
    print("Maximum absolute input differences", errors)
    np.testing.assert_allclose(rebuilt[COLUMNS], df[COLUMNS], atol=1e-9, rtol=0)
    return {key: float(f"{value:.1e}") for key, value in errors.items()}


def independent_metrics(sample):
    """Equal date weights, deterministic key tie-breaks, half-credit for tied predictions."""
    rows = []
    weights = 1 / np.log2([2, 3])
    for _, group in sample.dropna().groupby("date"):
        if len(group) < 3 or group.value.nunique() < 2 or group.target.nunique() < 2:
            continue
        ordered = group.sort_values(["value", "instrument_id"], ascending=[False, True])
        score = ordered.value.to_numpy()
        target = ordered.target.to_numpy()
        i, j = np.triu_indices(min(len(ordered), 5), k=1)
        outcomes = target[i] - target[j]
        valid = outcomes != 0
        credit = np.where(score[i] == score[j], 0.5, outcomes > 0)[valid]
        gains = target - target.min()
        rows.append(
            {
                "rank_ic": ordered.value.rank().corr(ordered.target.rank()),
                "head_pair_accuracy": credit.mean() if credit.size else np.nan,
                "ndcg_at_2": (weights @ gains[:2]) / (weights @ np.sort(gains)[::-1][:2]),
                "top2_net_return": target[:2].mean(),
                "head_pairs": len(credit),
            }
        )
    result = pd.DataFrame(rows)
    pairs = int(result.pop("head_pairs").sum())
    return {
        **result.mean().to_dict(),
        "head_pairs": pairs,
        "head_days": int(result.head_pair_accuracy.count()),
    }


def review_scores(df, raw, directed):
    (old,) = [r for r in read(HIST / "frozen.json")["outcomes"] if r["id"] == KEY]
    require(
        old["definition_hash"] == DEF
        and old["reason"] == "manual_exclusion"
        and old["statistical_result"] == "eligible"
        and old["expected_sign"] == -1,
        "Historical verdict changed",
    )
    checked = evaluate(df, raw, -1)
    require(checked["reason"] == "eligible" and PLAN["top_k"] == 2, "Current gate failed")
    result = {}
    for split in ("train", "validation"):
        eligible = df.date.between(*PLAN[split]) & df.tradable & df.target.notna()
        score = independent_metrics(directed.loc[eligible].assign(target=df.target))
        for src in (old[split], checked[split]):
            for metric, value in score.items():
                name = {"ndcg_at_2": "ndcg_at_k", "top2_net_return": "topk_net_return"}.get(
                    metric, metric
                )
                ref = src[name] if name in src else src["score"][name]
                np.testing.assert_allclose(value, ref, rtol=0, atol=1e-12)
        require(
            score["rank_ic"] > 0 and score["head_pair_accuracy"] > 0.505,
            "Statistical gate failed",
        )
        result[split] = {**score, "dates": PLAN[split], "coverage": checked[split]["coverage"]}
    return result


def description_impact(df, raw):
    """Measure the ranking impact of the omission without scoring a second proposal."""
    _, documented = reconstruct(df)
    eligible = df.tradable & df.target.notna() & raw.value.notna()
    sample = df.loc[eligible, KEYS].assign(executed=-raw.value, documented=-documented)
    sample = sample.sort_values(KEYS)
    ranks = sample.groupby("date")[["executed", "documented"]].rank(
        method="first", ascending=False
    )
    counts = {"dates": int(sample.date.nunique())}
    for k in (1, 2, 5):
        changes = ranks.executed.le(k) ^ ranks.documented.le(k)
        counts[f"top_{k}_set_changes"] = int(changes.groupby(sample.date).any().sum())
    return counts


def audit(root):
    df = panel("A", training=False)
    raw, meta = original(df)
    check_inputs(root, df)
    print("Description ranking impact", description_impact(df, raw))
    directed = raw.assign(value=raw.value * meta["expected_sign"])
    scores = review_scores(df, raw, directed)
    LOCAL.mkdir(parents=True, exist_ok=True)
    dest = LOCAL / f"{KEY[:8]}.parquet"
    if not dest.exists():
        directed.to_parquet(dest, index=False)
    pd.testing.assert_frame_equal(directed, pd.read_parquet(dest), check_exact=True)
    dest.chmod(0o400)
    record = dict(
        meta,
        **scores,
        id=KEY,
        short_id=KEY[:8],
        file=dest.name,
        sha256=file_hash(dest),
        oriented=True,
        orientation="expected_sign_applied_once",
        rows=len(directed),
        channel="A",
        fields=COLUMNS,
        source_reconstruction_absolute_tolerance=1e-9,
        temporal_checks=["prefix", "future_perturbation", "declared_window"],
        verdict="candidate_after_description_correction",
        historical_verdict="manual_exclusion",
    )
    freeze(LOCAL / "manifest.json", record)
    (LOCAL / "manifest.json").chmod(0o400)
    freeze(Path(__file__).with_name("evidence.json"), record)
    print("Candidate verified", record["sha256"], scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, required=True)
    audit(parser.parse_args().daily)
