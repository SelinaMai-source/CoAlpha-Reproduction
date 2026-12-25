"""Masked, physically separated input panels for two event-return experiments."""

from pathlib import Path
import argparse

import duckdb
import numpy as np
import pandas as pd

from coalpha.data import KEYS
from coalpha.micro_panel import _source, require
from coalpha.state import file_hash, freeze
from studies.intraday_v2.mine import check_boundary

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local/masked_pro"
A = {
    **{f"prev_{x}": "adjusted price" for x in ("open", "high", "low", "close")},
    **{f"high_{n}": "max adjusted high" for n in (20, 60)},
    **{f"low_{n}": "min adjusted low" for n in (20, 60)},
    **{f"volatility_{n}": "daily return sample std" for n in (5, 20)},
    **{
        f"{name}_{n}": unit
        for name, unit in [
            ("turnover", "mean turnover rate"),
            ("volume", "mean shares"),
            ("amount", "mean CNY"),
            ("close", "mean adjusted price"),
        ]
        for n in (5, 20, 60)
    },
    "upper_60": "count closing at upper limit",
    "lower_60": "count closing at lower limit",
}
B = {
    **{k + "_amount": "CNY" for k in ("first30m", "last30m", "am", "pm", "up_min", "down_min")},
    "up_min_volume": "shares",
    "down_min_volume": "shares",
}
FIELDS = {"A": A, "B": B}
LABELS = ["tradable", "target", "matured_on"]


def history(db, root, keys, year):
    """Prior normal exchange sessions. No current-session observations enter the windows."""
    for t in ("daily_raw", "daily_valuation", "daily_post_adjusted", "trade_calendar"):
        files = [
            str(f)
            for y in (year - 1, year)
            for f in sorted((root / t / f"year={y}").rglob("*.parquet"))
        ]
        db.read_parquet(files, hive_partitioning=False).filter(
            f"trade_date between date '{year - 1}-01-01' and date '{year}-12-31'"
        ).create_view(t, replace=True)
    db.register("events", keys)
    # Restrict source scans to instruments with an event this year, never to event dates.
    q = (
        """
    WITH cal AS (
      SELECT trade_date, row_number() OVER (ORDER BY trade_date) AS session
      FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
    ), data AS (
      SELECT d.trade_date, d.instrument_id,c.session,p.open_post,p.high_post,p.low_post,p.close_post,
          CASE WHEN v.available_at<=d.trade_date THEN v.turnover_rate END AS turnover,
          d.volume,d.amount,d.close/nullif(d.pre_close,0)-1 AS daily_ret,
          CAST(not d.paused AND abs(d.close-d.limit_up)<=0.005 AS INT) AS hit_upper,
          CAST(not d.paused AND abs(d.close-d.limit_down)<=0.005 AS INT) AS hit_lower
      FROM daily_raw d JOIN cal c USING(trade_date)
      LEFT JOIN daily_valuation v USING(trade_date,instrument_id)
      LEFT JOIN daily_post_adjusted p USING(trade_date,instrument_id)
      SEMI JOIN events e USING(instrument_id)
    ), lagged AS (
      SELECT trade_date AS date,instrument_id,
       lag(open_post) OVER w AS prev_open,lag(high_post) OVER w AS prev_high,
       lag(low_post) OVER w AS prev_low,lag(close_post) OVER w AS prev_close,
       max(high_post) OVER w20 AS high_20, max(high_post) OVER w60 AS high_60,
       min(low_post) OVER w20 AS low_20, min(low_post) OVER w60 AS low_60,
       stddev_samp(daily_ret) OVER w5 AS volatility_5,
       stddev_samp(daily_ret) OVER w20 AS volatility_20,
       sum(hit_upper) OVER w60 AS upper_60,sum(hit_lower) OVER w60 AS lower_60,
       count(*) OVER w60 AS history_count, session-lag(session) OVER w AS session_diff,
       """
        + ",".join(
            f"avg({src}) OVER w{n} AS {name}_{n}"
            for n in (5, 20, 60)
            for name, src in [
                ("turnover", "turnover"),
                ("amount", "amount"),
                ("volume", "volume"),
                ("close", "close_post"),
            ]
        )
        + """
      FROM data WINDOW w AS (PARTITION BY instrument_id ORDER BY session),
        w5 AS (PARTITION BY instrument_id ORDER BY session RANGE BETWEEN 5 PRECEDING AND 1 PRECEDING),
        w20 AS (PARTITION BY instrument_id ORDER BY session RANGE BETWEEN 20 PRECEDING AND 1 PRECEDING),
        w60 AS (PARTITION BY instrument_id ORDER BY session RANGE BETWEEN 60 PRECEDING AND 1 PRECEDING)
    )
    SELECT * FROM lagged SEMI JOIN events USING(date,instrument_id)
    """
    )
    d = db.sql(q).df()
    d.date = pd.to_datetime(d.date).astype("datetime64[ns]")
    d.loc[d.history_count < 60, list(A)] = np.nan
    require(
        d.loc[d.history_count.eq(60), "session_diff"].eq(1).all(), "Non-consecutive session"
    )
    return d[KEYS + list(A)]


def flow(db, root, archives, events, year):
    _source(db, archives, "minute_bars", year)
    _source(db, [root], "daily_money_flow", year)
    db.register("events", events)
    # Session endpoints 11:30 and 15:00 are merged with the preceding minute.
    d = db.sql("""
    WITH bars AS (
       SELECT m.trade_date AS date,m.instrument_id,m.bar_time,m.close,m.volume,m.amount,
              (epoch(m.bar_time)-epoch(m.trade_date)+28800)/60 AS clock_min,
              (epoch(m.event_available_at)-epoch(m.trade_date)+28800)/60 AS available
       FROM minute_bars m
    ), folded AS (
       SELECT date,instrument_id, CASE WHEN clock_min IN (690,900)
             THEN clock_min-1 ELSE clock_min END AS minute,
             arg_max(close,bar_time) AS price, sum(volume) AS vol,sum(amount) AS amt,
             bool_and(available BETWEEN clock_min AND 900) AS ok
       FROM bars GROUP BY 1,2,3
    ), seq AS (
       SELECT *,coalesce(lag(price) OVER(PARTITION BY date,instrument_id ORDER BY minute),open) AS prior_px
       FROM folded JOIN events USING(date,instrument_id)
    )
    SELECT date,instrument_id,count(*) AS n,bool_and(ok) AS timely,
        sum(amt) FILTER (minute<600) AS first30m_amount, sum(amt) FILTER (minute>=870) AS last30m_amount,
        sum(amt) FILTER (minute<690) AS am_amount, sum(amt) FILTER (minute>=780) AS pm_amount,
        sum(if(price>prior_px,amt,0)) AS up_min_amount,sum(if(price<prior_px,amt,0)) AS down_min_amount,
        sum(if(price>prior_px,vol,0)) AS up_min_volume,sum(if(price<prior_px,vol,0)) AS down_min_volume
    FROM seq GROUP BY 1,2 ORDER BY 1,2
    """).df()
    d.date = d.date.astype("datetime64[ns]")
    require(
        d.n.eq(240).all() and d.timely.all() and len(d) == len(events),
        "Missing or delayed minute",
    )
    active = db.sql("""SELECT count(*) FROM events e JOIN daily_money_flow f
          ON f.trade_date=e.date AND f.instrument_id=e.instrument_id
          WHERE f.available_at<=e.date AND f.inflow_s IS NOT NULL AND f.outflow_s IS NOT NULL
          AND f.inflow_l IS NOT NULL AND f.outflow_l IS NOT NULL""").fetchone()[0]
    return d[KEYS + list(B)], int(active)


def build(source, daily, archives, out):
    check_boundary(source)
    old = pd.read_parquet(
        source,
        columns=KEYS
        + LABELS
        + ["open", "first30m_amount", "last30m_amount", "up_min_amount", "down_min_amount"],
    )
    old = old.sort_values(KEYS, ignore_index=True)
    require(not old.duplicated(KEYS).any(), "Non-unique events")
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / (k + ".parquet") for k in FIELDS}
    audit = {"input": file_hash(source), "years": [], "panels": {}}
    panels = {"A": [], "B": []}
    with duckdb.connect(":memory:") as db:
        db.execute("SET threads=4")
        for y in range(2018, 2024):
            events = old.loc[old.date.dt.year.eq(y)].reset_index(drop=True)
            require(len(events) > 0, "Missing year")
            a = history(db, daily, events[KEYS], y)
            b, n = flow(db, daily, archives, events[KEYS + ["open"]], y)
            for k, d in {"A": a, "B": b}.items():
                part = events[KEYS + LABELS].merge(
                    d, on=KEYS, validate="one_to_one", how="left"
                )
                require(len(d) == len(events), "Unmatched event panel")
                panels[k].append(part)
            for c in ("first30m_amount", "last30m_amount", "up_min_amount", "down_min_amount"):
                require(
                    np.allclose(events[c], b[c], atol=0.01, rtol=1e-8),
                    "Minute archive mismatch",
                )
            row = {
                "year": y,
                "events": len(events),
                "timely_size_flow": n,
                "complete_history": int(a[list(A)].notna().all(axis=1).sum()),
            }
            print(row, flush=True)
            audit["years"].append(row)
    for k, path in paths.items():
        panel = pd.concat(panels[k], ignore_index=True)
        if not path.exists():
            panel.to_parquet(path, index=False)
        check_boundary(path)
        pd.testing.assert_frame_equal(panel, pd.read_parquet(path), check_exact=True)
        audit["panels"][k] = file_hash(path)
    freeze(out / "inputs.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--daily", type=Path, required=True)
    p.add_argument("--minute", type=Path, nargs="+", required=True)
    args = p.parse_args()
    build(args.events, args.daily, args.minute, WORK)
