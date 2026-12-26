"""Event panels with explicit exchange-session lags and physically separate fields."""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from coalpha.micro_panel import KEYS, _source, require
from coalpha.state import file_hash, freeze, read
from studies.intraday_v2.mine import check_boundary
from studies.masked_pro.panel import LABELS, ROOT, A, B
from studies.masked_pro.panel import WORK as PRIOR

WORK = ROOT / ".local/head_focus"
FIELDS = {
    "A": {
        **{
            k: A[k]
            for k in (
                "upper_60",
                "lower_60",
                "volatility_5",
                "volatility_20",
                "turnover_5",
                "turnover_20",
                "turnover_60",
                "high_60",
                "prev_close",
            )
        },
        "premium_60": "mean next-open return following prior upper-limit closes, zero if absent",
        "supply_60": "fraction of historical amount above prior close measured by adjusted daily VWAP",
    },
    "B": {
        **B,
        "early_tail_amount": "CNY traded at upper limit in 14:30-14:44 local minute bins",
        "late_tail_amount": "CNY traded at upper limit in 14:45-14:59 local minute bins",
        "prev_main_flow": "prior session main net flow / turnover, zero when unavailable",
        "prev_retail_flow": "prior session retail net flow / turnover, zero when unavailable",
    },
}


def prepare_year(db, daily, archives, keys, year):
    require(2018 <= year <= 2023, "Development years only")
    for name in ("daily_raw", "daily_post_adjusted", "trade_calendar", "daily_money_flow"):
        partitions = [
            str(p)
            for y in (year - 1, year)
            for p in sorted((daily / name / f"year={y}").rglob("*.parquet"))
        ]
        db.read_parquet(partitions, hive_partitioning=False).filter(
            f"trade_date between date '{year - 1}-01-01' and date '{year}-12-31'"
        ).create_view(name, replace=True)
    db.register("events", keys)
    db.execute("""
    CREATE OR REPLACE TEMP TABLE observations AS
    WITH cal AS (
      SELECT trade_date, row_number() OVER (ORDER BY trade_date) AS seq
      FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
    )
    SELECT d.trade_date AS date, d.instrument_id, seq, d.limit_up, d.paused,
           abs(d.close-d.limit_up)<=0.005 AND NOT d.paused AS upper_hit,
           d.open/nullif(d.pre_close,0)-1 AS premium, d.amount, a.close_post,
           d.amount/nullif(d.volume,0) * a.close_post/nullif(d.close,0) AS vwap
    FROM daily_raw d JOIN cal USING(trade_date)
    LEFT JOIN daily_post_adjusted a USING(trade_date,instrument_id)
    SEMI JOIN events USING(instrument_id)
    """)
    db.execute("""
    CREATE OR REPLACE TEMP TABLE first_events AS
    SELECT t.date, t.instrument_id, t.seq, t.limit_up, p.close_post,
           f.main_net_inflow/nullif(f.turnover_value,0) AS main,
           f.retail_net_inflow/nullif(f.turnover_value,0) AS retail
    FROM observations t JOIN events USING(date,instrument_id)
    JOIN observations p ON p.instrument_id=t.instrument_id AND p.seq=t.seq-1
    LEFT JOIN daily_money_flow f ON f.instrument_id=t.instrument_id AND f.trade_date=p.date
        AND f.available_at<t.date
    WHERE t.upper_hit AND NOT p.upper_hit AND NOT p.paused
    """)
    # A memory requires two sessions in the past window. Even T-1 hits cannot use T's open.
    history = db.sql("""
    WITH lagged AS (
      SELECT *, lag(upper_hit) OVER w AND seq-lag(seq) OVER w=1 AS prior_upper
      FROM observations WINDOW w AS (PARTITION BY instrument_id ORDER BY seq)
    )
    SELECT t.date,t.instrument_id,
      CASE WHEN count(*)=60 THEN coalesce(avg(h.premium)
        FILTER(h.prior_upper AND h.seq>t.seq-60 AND NOT h.paused),0) END AS premium_60,
      CASE WHEN count(*)=60 AND count(h.close_post)=60 THEN
        sum(if(h.vwap>t.close_post,h.amount,0))/nullif(sum(h.amount),0) END AS supply_60
    FROM first_events t JOIN lagged h ON h.instrument_id=t.instrument_id
      AND h.seq BETWEEN t.seq-60 AND t.seq-1 GROUP BY 1,2 ORDER BY 1,2
    """).df()
    _source(db, archives, "minute_bars", year)
    # Use only the last two 15-minute buckets. No timing or count is exposed.
    intraday = db.sql("""
    WITH prices AS (
      SELECT trade_date AS date, instrument_id, bar_time, close, amount,
          (epoch(bar_time)-epoch(trade_date)+28800)/60 AS minute,
          (epoch(event_available_at)-epoch(trade_date)+28800)/60 AS available
      FROM minute_bars
    ), bins AS (
      SELECT date,instrument_id, least(minute,899) AS minute_id,
          arg_max(close,bar_time) AS px,sum(amount) AS amount,
          bool_and(available BETWEEN minute AND 900) AS timely
      FROM prices WHERE minute>=870 GROUP BY 1,2,3
    )
    SELECT date,instrument_id, count(*) AS n, bool_and(timely) AS ok,
      sum(if(abs(px-limit_up)<=0.005 AND minute_id<885,amount,0)) AS early_tail_amount,
      sum(if(abs(px-limit_up)<=0.005 AND minute_id>=885,amount,0)) AS late_tail_amount,
      first(main) AS prev_main_flow, first(retail) AS prev_retail_flow
    FROM bins JOIN first_events USING(date,instrument_id)
    GROUP BY 1,2 ORDER BY 1,2
    """).df()
    require(intraday.n.eq(30).all() and intraday.ok.all(), "Incomplete minute data")
    for part in (history, intraday):
        part.date = part.date.astype("datetime64[ns]")
    pd.testing.assert_frame_equal(history[KEYS], intraday[KEYS])
    cols = ["prev_main_flow", "prev_retail_flow"]
    timely = int(intraday[cols].notna().all(axis=1).sum())
    intraday[cols] = intraday[cols].fillna(0)
    return {"A": history, "B": intraday.drop(columns=["n", "ok"])}, timely


def build(daily, archives):
    WORK.mkdir(parents=True, exist_ok=True)
    inputs = read(PRIOR / "inputs.json")["panels"]
    audit = {"inputs": inputs, "panels": {}, "years": []}
    old = {}
    for key, fields in FIELDS.items():
        source = PRIOR / f"{key}.parquet"
        check_boundary(source)
        require(file_hash(source) == inputs[key], "Input hash mismatch")
        old[key] = pd.read_parquet(
            source, columns=KEYS + LABELS + [k for k in fields if k in A or k in B]
        )
    pd.testing.assert_frame_equal(old["A"][KEYS + LABELS], old["B"][KEYS + LABELS])
    panels = {"A": [], "B": []}
    with duckdb.connect(":memory:", config={"threads": 4}) as db:
        for year in range(2018, 2024):
            keys = old["A"].loc[old["A"].date.dt.year.eq(year), KEYS]
            parts, timely = prepare_year(db, daily, archives, keys, year)
            row = {
                "year": year,
                "events": len(keys),
                "first_events": len(parts["A"]),
                "lag_flow": timely,
            }
            audit["years"].append(row)
            print(row, flush=True)
            for key, part in parts.items():
                panels[key].append(part)
    for key, parts in panels.items():
        extra = pd.concat(parts, ignore_index=True)
        data = (
            old[key]
            .merge(extra, on=KEYS, validate="one_to_one")
            .sort_values(KEYS, ignore_index=True)
        )
        require(len(data) == len(extra) and len(extra) > 0, "Unmatched events")
        path = WORK / f"{key}.parquet"
        if not path.exists():
            data.to_parquet(path, index=False)
        check_boundary(path)
        pd.testing.assert_frame_equal(data, pd.read_parquet(path), check_exact=True)
        audit["panels"][key] = file_hash(path)
    freeze(WORK / "inputs.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--minute", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    build(args.daily, args.minute)
