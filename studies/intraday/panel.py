"""Daily panel of all archived upper-limit closes, including repeated events.

The default build reads only completed development partitions. Daily targets
use the next two exchange sessions, never the next two observed events.

Install DuckDB (tested with 1.5.4) alongside the research dependencies. Run
python -m studies.intraday.panel --daily DAILY_ROOT --minutes ARCHIVE_A ARCHIVE_B
--out OUTPUT.parquet. Add --verify to compare every field against an existing
output without replacing it. Add --replay only after freezing the definitions,
using a separate destination for the 22-column feature-only panel.

Each year's audit counts raw unpaused positive-volume and positive-amount
closes within half a tick of a positive upper limit. An anti-join by trade date
and instrument counts missing archive events. No substitution is made. The
minute checks compare continuous session sums with daily volume and amount
and test the last minute print against the official close. Mismatches are
disclosed without filtering on them.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from hashlib import sha256
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

START = date(2018, 1, 1)
DEV_END = date(2023, 12, 31)
REPLAY_END = date(2026, 7, 24)
DAILY = ["open", "high", "low", "close", "volume", "amount", "turnover"]
INTRADAY = [
    "first30m_amount",
    "am_amount",
    "pm_amount",
    "last30m_amount",
    "am_ret",
    "pm_ret",
    "intraday_vwap",
    "intraday_min_ret_std",
    "high_min_frac",
    "low_min_frac",
    "touch_limit_mins",
    "close_at_limit_flag",
    "first_touch_limit_frac",
]
FEATURES = DAILY + INTRADAY
KEY = ["trade_date", "instrument_id"]
MINUTES = np.r_[570:690, 780:900]
EXTENDED = np.r_[570:691, 780:901]
TOL = 0.005


def require(value, message):
    if not value:
        raise ValueError(message)


def _files(roots, table, year, end):
    pattern = (
        f"trade_date={year}-*/*.parquet"
        if table == "minute_bars"
        else f"year={year}/**/*.parquet"
    )
    files = []
    for root in roots:
        for p in (root / table).glob(pattern):
            if table == "minute_bars" and date.fromisoformat(p.parent.name[11:]) > end:
                continue
            if (
                p.parent.name.startswith("month=")
                and date(year, int(p.parent.name[6:]), 1) > end
            ):
                continue
            files.append(str(p))
    require(files, f"Missing {table} year {year}")
    return sorted(files)


def _source(db, roots, table, year, end, carry=False):
    paths = _files(roots, table, year, end)
    if carry and year < end.year and year not in (2021, 2023):
        paths += _files(roots, table, year + 1, end)
    t = db.read_parquet(paths, hive_partitioning=False)
    t.filter(
        f"trade_date between DATE '{year}-01-01' and DATE '{end.isoformat()}'"
    ).create_view(table, replace=True)


def _events(db, root, archives, year, end, replay=False):
    _source(db, [root], "daily_raw", year, end, carry=not replay)
    _source(db, [root], "daily_valuation", year, end)
    _source(db, archives, "selection", year, end)
    query = """
        SELECT s.trade_date,s.instrument_id,d.open,d.high,d.low,d.close,d.volume,d.amount,
               CASE WHEN v.available_at<=s.trade_date THEN v.turnover_rate END AS turnover,
               d.limit_up,d.paused,s.close AS archived_close,s.limit_up AS archived_limit
        FROM selection s
        LEFT JOIN daily_raw d USING(trade_date,instrument_id)
        LEFT JOIN daily_valuation v USING(trade_date,instrument_id)
    """
    if not replay:
        # Only labels need next-session prices. Never load adjustment
        # partitions or compute forward returns in the replay process.
        for table in ("trade_calendar", "daily_post_adjusted"):
            _source(db, [root], table, year, end, carry=True)
        query = f"""
        WITH events AS ({query}), cal AS (
            SELECT trade_date,lead(trade_date) over (order by trade_date) AS d1,
                   lead(trade_date,2) over (order by trade_date) AS d2
            FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
        )
        SELECT s.*,cal.d1,cal.d2,b.open AS entry_open,b.limit_up AS entry_limit,
               b.paused AS entry_paused,e.paused AS exit_paused,
               p1.open_post AS entry_post,p2.open_post AS exit_post
        FROM events s
        LEFT JOIN cal USING(trade_date)
        LEFT JOIN daily_raw b ON b.trade_date=cal.d1 AND b.instrument_id=s.instrument_id
        LEFT JOIN daily_raw e ON e.trade_date=cal.d2 AND e.instrument_id=s.instrument_id
        LEFT JOIN daily_post_adjusted p1 ON p1.trade_date=cal.d1 AND p1.instrument_id=s.instrument_id
        LEFT JOIN daily_post_adjusted p2 ON p2.trade_date=cal.d2 AND p2.instrument_id=s.instrument_id
        """
    frame = db.execute(query + " ORDER BY s.trade_date,s.instrument_id").df()
    require(
        len(frame) > 0
        and not frame.duplicated(KEY).any()
        and not frame[KEY].isna().any().any(),
        "Event keys",
    )
    require(
        np.allclose(frame.close, frame.archived_close, rtol=0, atol=TOL)
        and np.allclose(frame.limit_up, frame.archived_limit, rtol=0, atol=TOL)
        and (frame.close - frame.limit_up).abs().le(TOL).all(),
        "Raw price mismatch",
    )
    return frame


def _coverage(db, year):
    n, missing = db.execute(
        """
        SELECT count(*),count(*) FILTER (WHERE s.instrument_id IS NULL)
        FROM daily_raw d LEFT JOIN selection s USING(trade_date,instrument_id)
        WHERE year(d.trade_date)=? AND NOT d.paused AND d.volume>0 AND d.amount>0
          AND d.limit_up>0 AND d.close>0 AND abs(d.close-d.limit_up)<=?
    """,
        [year, TOL],
    ).fetchone()
    return {"daily_eligible_closes": n, "without_minute_archive": missing}


def _targets(frame, end):
    d = frame.trade_date
    cap = pd.Series(pd.Timestamp(end), index=frame.index)
    cap.loc[d.dt.year <= 2023] = pd.Timestamp(DEV_END)
    cap.loc[d.dt.year <= 2021] = pd.Timestamp("2021-12-31")
    ok = (
        (
            frame.paused.eq(False)
            & frame.entry_paused.eq(False)
            & frame.exit_paused.eq(False)
            & frame.d1.gt(d)
            & frame.d2.gt(frame.d1)
            & frame.d2.le(cap)
            & frame.d2.le(pd.Timestamp(end))
            & frame.entry_open.gt(0)
            & frame.entry_open.lt(frame.entry_limit - TOL)
            & frame.entry_post.gt(0)
            & frame.exit_post.gt(0)
        )
        .fillna(False)
        .astype(bool)
    )
    target = (frame.exit_post / frame.entry_post - 1.0).where(ok)
    require(np.isfinite(target[ok]).all(), "Invalid adjusted target")
    return ok, target


def _minutes(db, archives, frame, year, end):
    _source(db, archives, "minute_bars", year, end)
    order = frame[KEY].assign(seq=np.arange(len(frame), dtype=np.int32))
    db.register("keys", order)
    try:
        data = db.execute("""
            SELECT k.seq,
                   (epoch(m.bar_time)-epoch(m.trade_date)+28800) AS second,
                   (epoch(m.event_available_at)-epoch(m.trade_date)+28800) AS visible,
                   m.high,m.low,m.close,m.volume,m.amount
            FROM minute_bars m LEFT JOIN keys k USING(trade_date,instrument_id)
            ORDER BY k.seq,m.bar_time
        """).fetchnumpy()
    finally:
        db.unregister("keys")
    require(not any(np.ma.is_masked(v) for v in data.values()), "Null or unmatched minute row")
    counts = np.bincount(data.pop("seq"), minlength=len(frame))
    require(np.isin(counts, (240, 242)).all(), "Incomplete minute groups")
    offsets = np.cumsum(counts) - counts
    chunks = []
    for expected in (MINUTES, EXTENDED):
        idx = np.flatnonzero(counts == len(expected))
        if not len(idx):
            continue
        take = offsets[idx, None] + np.arange(len(expected))
        grid = {k: v[take] for k, v in data.items()}
        require((grid.pop("second") == expected * 60).all(), "Invalid intraday clock")
        visible = grid.pop("visible")
        require(
            ((visible >= expected * 60) & (visible <= 15 * 3600)).all(),
            "Late or impossible minute availability",
        )
        if len(expected) == 242:
            grid = _fold_endpoints(grid)
        chunks.append(_aggregate(frame.iloc[idx], grid))
    return pd.concat(chunks).sort_index(), int((counts == 242).sum())


def _fold_endpoints(grid):
    """Merge 11:30 and 15:00 prints into their respective final session bins."""
    result = {}
    for name, x in grid.items():
        a = x.reshape(len(x), 2, 121)
        y = a[:, :, :120].copy()
        combine = {"amount": np.add, "volume": np.add, "high": np.maximum, "low": np.minimum}
        y[:, :, -1] = (
            a[:, :, -1] if name == "close" else combine[name](a[:, :, -2], a[:, :, -1])
        )
        result[name] = y.reshape(len(x), 240)
    return result


def _aggregate(frame, data):
    for col, values in data.items():
        require(
            values.shape == (len(frame), 240)
            and np.isfinite(values).all()
            and (values >= 0).all(),
            f"Invalid minute {col}",
        )
    close = data["close"]
    high, low = data["high"], data["low"]
    amount = data["amount"]
    vol = data["volume"].sum(axis=1)
    require((vol > 0).all() and (close > 0).all(), "Invalid minute prices or volume")
    day_open = frame.open.to_numpy(float)
    hit = high >= frame.limit_up.to_numpy(float)[:, None] - TOL
    returns = close / np.column_stack([day_open, close[:, :-1]]) - 1
    return pd.DataFrame(
        {
            "first30m_amount": amount[:, :30].sum(axis=1),
            "am_amount": amount[:, :120].sum(axis=1),
            "pm_amount": amount[:, 120:].sum(axis=1),
            "last30m_amount": amount[:, -30:].sum(axis=1),
            "am_ret": close[:, 119] / day_open - 1,
            "pm_ret": frame.close.to_numpy(float) / close[:, 119] - 1,
            "intraday_vwap": amount.sum(axis=1) / vol,
            "intraday_min_ret_std": returns.std(axis=1, ddof=1),
            "high_min_frac": (high.argmax(axis=1) + 1) / 240,
            "low_min_frac": (low.argmin(axis=1) + 1) / 240,
            "touch_limit_mins": hit.sum(axis=1),
            "close_at_limit_flag": (frame.close - frame.limit_up).abs().le(TOL).astype(int),
            "first_touch_limit_frac": np.where(
                hit.any(axis=1), (hit.argmax(axis=1) + 1) / 240, np.nan
            ),
            "_minute_volume": vol,
            "_last_price": close[:, -1],
        },
        index=frame.index,
    )


def build(daily, minutes, out, replay=False, verify=False):
    end = REPLAY_END if replay else DEV_END
    summaries = []
    pieces = []
    fields = [*KEY, *FEATURES] + ([] if replay else ["tradable", "target"])
    with duckdb.connect(":memory:") as db:
        db.execute("SET threads=8")
        for year in range(START.year, end.year + 1):
            f = _events(db, daily, minutes, year, end, replay)
            g, expanded = _minutes(db, minutes, f, year, end)
            f = f.join(g, validate="one_to_one")
            audit = {
                "year": year,
                "sessions": int(f.trade_date.nunique()),
                "rows": len(f),
                **_coverage(db, year),
                "endpoint_merges": expanded,
                "missing_turnover": int(f.turnover.isna().sum()),
                "no_touch": int((f.touch_limit_mins == 0).sum()),
                "minute_volume_relative_error_over_0.001": int(
                    (abs(f._minute_volume / f.volume - 1) > 0.001).sum()
                ),
                "minute_amount_relative_error_over_0.001": int(
                    (abs((f.am_amount + f.pm_amount) / f.amount - 1) > 0.001).sum()
                ),
                "minute_last_diff_over_half_tick": int(
                    ((f._last_price - f.close).abs() > TOL).sum()
                ),
            }
            if not replay:
                f["tradable"], f["target"] = _targets(f, end)
                audit["tradable"] = int(f.tradable.sum())
            print(audit, flush=True)
            summaries.append(audit)
            pieces.append(f[fields])
    panel = pd.concat(pieces, ignore_index=True).rename(columns={"trade_date": "date"})
    panel["date"] = panel.date.astype("datetime64[ns]")
    require(
        panel.date.max().date() <= end
        and not panel.duplicated(["date", "instrument_id"]).any(),
        "Panel boundary",
    )
    columns = panel[FEATURES].to_numpy(float)
    require(not np.isinf(columns).any(), "Nonfinite feature")
    out = Path(out)
    if verify:
        pd.testing.assert_frame_equal(panel, pd.read_parquet(out), check_exact=True)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as stream:
            out.chmod(0o600)
            panel.to_parquet(stream, index=False, compression="zstd")
    summary = {
        "rows": len(panel),
        "first": str(panel.date.min().date()),
        "last": str(panel.date.max().date()),
        "features": FEATURES,
        "years": summaries,
        "sha256": sha256(out.read_bytes()).hexdigest(),
        "universe": "All archived upper-limit closing events, including consecutive dates. No other assets or sessions are implied.",
        "clock": "Local 09:30-11:29 and 13:00-14:59, 240 bins. Additional endpoint prints merge into the preceding bin. Minute data must be marked available by 15:00 local time.",
        "coverage": "Count positive close, volume, amount and upper limit, unpaused, within half a tick of that limit. Count missing keys by anti-joining the daily marks to the archive selection.",
        "frequency": "Observations for an instrument can be separated by days without a closing event.",
        "statistics": "Simple close-to-close minute returns start at the official open. Dispersion uses ddof=1. Morning ends at the last morning print. Afternoon ends at the official close. Time fractions use one-based first extrema and touches out of 240. VWAP uses minute sums.",
        "turnover": "Daily turnover rate in fractional units, included only when the vendor availability date is on or before the observation date.",
    }
    if not replay:
        summary["tradable"] = int(panel.tradable.sum())
        summary["target"] = (
            "Adjusted open two exchange sessions ahead over next adjusted open minus one. Require unpaused observations and an entry open below the upper limit. Purge split crossings."
        )
    audit_path = out.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    audit_path.chmod(0o600)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", type=Path, required=True)
    ap.add_argument("--minutes", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--verify", action="store_true")
    opts = ap.parse_args()
    build(opts.daily, opts.minutes, opts.out, opts.replay, opts.verify)
