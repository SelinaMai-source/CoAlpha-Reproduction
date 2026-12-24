"""Close-event panel built from completed exchange sessions and one-minute bars.

The builder only enumerates development partitions. It keeps every archived
event, including repeat closes. Only the current session is used by aggregate().
The mask, maturity and net target are reserved for evaluation.
"""

from __future__ import annotations

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

START = date(2018, 1, 1)
TRAIN_END = date(2021, 12, 31)
DEV_END = date(2023, 12, 31)
TOL = 0.005
COST = 0.0005
KEYS = ["date", "instrument_id"]
SOURCE_KEYS = ["trade_date", "instrument_id"]
DAY = ["open", "high", "low", "close", "volume", "amount", "turnover"]
INTRADAY = {
    "intraday_vwap": ("CNY/share", "Session minute amount divided by minute share volume"),
    "first30m_amount": ("CNY", "Amount in the first 30 session minutes"),
    "last30m_amount": ("CNY", "Amount in the last 30 session minutes"),
    "touch_limit_mins": ("minutes", "Number of minute highs touching the upper limit"),
    "first_touch_limit_frac": ("fraction", "One-based first touch minute divided by 240"),
    "min_after_first_limit_low": (
        "CNY/share",
        "Lowest price strictly after the first touch minute",
    ),
    "non_limit_mins_after_first": (
        "minutes",
        "Minutes closing below the upper limit strictly after the first touch minute",
    ),
    "after_first_limit_amount": ("CNY", "Amount strictly after the first touch minute"),
    "mins_3pct_to_limit": (
        "minutes",
        "Elapsed session minutes from first high at least 3% above reference close to first upper-limit touch",
    ),
    "pre_limit_10m_amount": (
        "CNY",
        "Amount in up to 10 available minutes strictly before the first touch minute",
    ),
    "up_min_amount": (
        "CNY",
        "Amount in minutes rising versus previous minute close, first versus session open",
    ),
    "down_min_amount": (
        "CNY",
        "Amount in minutes falling versus previous minute close, first versus session open",
    ),
    "seal_first30m_vol": (
        "shares",
        "Volume in up to 30 available minutes strictly after first minute closing at the upper limit",
    ),
    "seal_last30m_vol": ("shares", "Volume in the last 30 session minutes"),
}
FEATURES = [*DAY, *INTRADAY]
ORIGINAL = FEATURES[:12]
CLOCK = np.r_[570:690, 780:900]
EXTENDED = np.r_[570:691, 780:901]


def require(value, message):
    if not value:
        raise ValueError(message)


def schema():
    cols = {k: ("CNY/share", f"Unadjusted daily {k}") for k in DAY[:4]}
    cols.update(
        volume=("shares", "Total daily share volume"),
        amount=("CNY", "Total daily turnover amount"),
        turnover=("fraction", "Daily turnover rate available by session date"),
    )
    cols.update(INTRADAY)
    fields = {
        k: {"unit": u, "meaning": m, "visible_at": "session close", "history": 1}
        for k, (u, m) in cols.items()
    }
    return {
        "fields": fields,
        "target_col": "target",
        "tradable_col": "tradable",
        "maturity_col": "matured_on",
        "fitness_mode": "topk_event",
        "k": 2,
        "horizon": 2,
        "cost_bps": 0,
        "development_start": "2018-01-02",
        "development_end": "2023-12-31",
        "max_pool_corr": 0.60,
        "enforce_expected_sign": True,
        "enable_llm_review": True,
        "max_transport_attempts": 300,
    }


def aggregate(frame, grid):
    """Compute within-day observations. Neither labels nor subsequent prices are inputs."""
    for name in ("high", "low", "close", "volume", "amount"):
        v = grid[name]
        require(
            v.shape == (len(frame), 240) and np.isfinite(v).all() and (v >= 0).all(),
            f"Invalid minute {name}",
        )
    high, low, close = grid["high"], grid["low"], grid["close"]
    amount, volume = grid["amount"], grid["volume"]
    total_volume = volume.sum(axis=1)
    require((close > 0).all() and (total_volume > 0).all(), "Invalid minute close or volume")
    prior = np.column_stack([frame.open.to_numpy(float), close[:, :-1]])
    idx = np.arange(240)[None, :]
    limit = frame.limit_up.to_numpy(float)[:, None] - TOL
    hits = high >= limit
    seals = close >= limit
    touched = hits.any(axis=1)
    first = hits.argmax(axis=1)
    sealed = seals.any(axis=1)
    seal = seals.argmax(axis=1)
    elapsed = idx - first[:, None]
    since_seal = idx - seal[:, None]
    after = elapsed > 0
    low_after = np.where(after & (low > 0), low, np.inf).min(axis=1)
    ref = frame.pre_close.to_numpy(float)[:, None]
    reached = (ref > 0) & (high >= ref * 1.03 - 1e-10)
    jump = reached.argmax(axis=1)
    return pd.DataFrame(
        {
            "intraday_vwap": amount.sum(axis=1) / total_volume,
            "first30m_amount": amount[:, :30].sum(axis=1),
            "last30m_amount": amount[:, -30:].sum(axis=1),
            "touch_limit_mins": hits.sum(axis=1),
            "first_touch_limit_frac": np.where(touched, (first + 1) / 240, np.nan),
            "min_after_first_limit_low": np.where(
                touched & np.isfinite(low_after), low_after, np.nan
            ),
            "non_limit_mins_after_first": np.where(
                touched, (after & ~seals).sum(axis=1), np.nan
            ),
            "after_first_limit_amount": np.where(
                touched, np.where(after, amount, 0).sum(axis=1), np.nan
            ),
            "mins_3pct_to_limit": np.where(
                touched & reached.any(axis=1) & (jump <= first), first - jump, np.nan
            ),
            "pre_limit_10m_amount": np.where(
                touched,
                np.where((elapsed >= -10) & (elapsed < 0), amount, 0).sum(axis=1),
                np.nan,
            ),
            "up_min_amount": np.where(close > prior, amount, 0).sum(axis=1),
            "down_min_amount": np.where(close < prior, amount, 0).sum(axis=1),
            "seal_first30m_vol": np.where(
                sealed,
                np.where((since_seal > 0) & (since_seal <= 30), volume, 0).sum(axis=1),
                np.nan,
            ),
            "seal_last30m_vol": volume[:, -30:].sum(axis=1),
        },
        index=frame.index,
    )


def targets(frame):
    """Exchange-calendar entry and exit. Missing and split-crossing outcomes remain null."""
    date0 = frame.trade_date
    cap = pd.Series(pd.Timestamp(DEV_END), index=frame.index)
    cap.loc[date0 <= pd.Timestamp(TRAIN_END)] = pd.Timestamp(TRAIN_END)
    mature = frame.d1.gt(date0) & frame.d2.gt(frame.d1) & frame.d2.le(cap)
    prices = frame[["entry_open", "entry_high", "entry_low", "entry_close"]]
    locked = prices.sub(frame.entry_limit, axis=0).abs().le(TOL).all(axis=1)
    ok = (
        (
            mature
            & frame.paused.eq(False)
            & frame.entry_paused.eq(False)
            & frame.exit_paused.eq(False)
            & frame.volume.gt(0)
            & frame.entry_volume.gt(0)
            & frame.exit_volume.gt(0)
            & prices.gt(0).all(axis=1)
            & frame.entry_limit.gt(0)
            & ~locked
            & frame.entry_post.gt(0)
            & frame.exit_post.gt(0)
        )
        .fillna(False)
        .astype(bool)
    )
    net = frame.exit_post.where(ok) * (1 - COST) / (frame.entry_post.where(ok) * (1 + COST)) - 1
    require(np.isfinite(net[ok]).all(), "Invalid adjusted target")
    return ok, net, frame.d2.where(mature).astype("datetime64[ns]")


def _source(db, roots, table, year, carry=False):
    """Prune by physical partition first, then push the trade_date predicate into Parquet."""
    require(START.year <= year <= DEV_END.year, "Development years only")
    bound = TRAIN_END if year <= TRAIN_END.year else DEV_END
    last = year + int(carry and year < bound.year)
    files = []
    for y in range(year, last + 1):
        pattern = (
            f"trade_date={y}-*/*.parquet"
            if table == "minute_bars"
            else f"year={y}/**/*.parquet"
        )
        paths = sorted(str(p) for root in roots for p in (Path(root) / table).glob(pattern))
        require(paths, f"Missing {table} in {y}")
        files.extend(paths)
    lo, hi = date(year, 1, 1), date(last, 12, 31)
    require(hi <= bound, "Invalid source bound")
    raw = db.read_parquet(files, hive_partitioning=False)
    raw.filter(f"trade_date BETWEEN DATE '{lo}' AND DATE '{hi}'").create_view(
        table, replace=True
    )
    first_date, last_date = db.sql(
        f"SELECT min(trade_date),max(trade_date) FROM {table}"
    ).fetchone()
    require(
        first_date is not None and lo <= first_date <= last_date <= hi,
        "Invalid trade_date range",
    )


def _events(db, root, archives, year):
    for table in ("daily_raw", "trade_calendar", "daily_post_adjusted"):
        _source(db, [root], table, year, carry=True)
    _source(db, [root], "daily_valuation", year)
    _source(db, archives, "selection", year)
    frame = db.sql("""
        WITH cal AS (
           SELECT trade_date,lead(trade_date) OVER(ORDER BY trade_date) d1,
                  lead(trade_date,2) OVER(ORDER BY trade_date) d2
           FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
        )
        SELECT s.trade_date,s.instrument_id,d.open,d.high,d.low,d.close,d.volume,d.amount,
            CASE WHEN v.available_at<=s.trade_date THEN v.turnover_rate END AS turnover,
            d.pre_close,d.limit_up,d.paused,s.close AS archived_close,s.limit_up AS archived_limit,
            cal.d1,cal.d2,b.open AS entry_open,b.high AS entry_high,b.low AS entry_low,
            b.close AS entry_close,b.limit_up AS entry_limit,b.paused AS entry_paused,
            b.volume AS entry_volume,e.paused AS exit_paused,e.volume AS exit_volume,
            p1.open_post AS entry_post,p2.close_post AS exit_post
        FROM selection s
        LEFT JOIN daily_raw d USING(trade_date,instrument_id)
        LEFT JOIN daily_valuation v USING(trade_date,instrument_id)
        LEFT JOIN cal USING(trade_date)
        LEFT JOIN daily_raw b ON b.trade_date=cal.d1 AND b.instrument_id=s.instrument_id
        LEFT JOIN daily_raw e ON e.trade_date=cal.d2 AND e.instrument_id=s.instrument_id
        LEFT JOIN daily_post_adjusted p1 ON p1.trade_date=cal.d1 AND p1.instrument_id=s.instrument_id
        LEFT JOIN daily_post_adjusted p2 ON p2.trade_date=cal.d2 AND p2.instrument_id=s.instrument_id
        ORDER BY s.trade_date,s.instrument_id
    """).df()
    require(
        len(frame)
        and frame.trade_date.dt.year.eq(year).all()
        and not frame.duplicated(SOURCE_KEYS).any()
        and not frame[SOURCE_KEYS].isna().any().any(),
        "Event keys",
    )
    require(
        np.allclose(frame.close, frame.archived_close, rtol=0, atol=TOL)
        and np.allclose(frame.limit_up, frame.archived_limit, rtol=0, atol=TOL)
        and (frame.close - frame.limit_up).abs().le(TOL).all(),
        "Raw price mismatch",
    )
    return frame


def _fold(grid):
    """Merge additional exchange endpoint prints into the previous minute of each session."""
    out = {}
    for field, x in grid.items():
        chunk = x.reshape(len(x), 2, 121)
        z = chunk[:, :, :120].copy()
        op = {"high": np.maximum, "low": np.minimum, "volume": np.add, "amount": np.add}
        z[:, :, -1] = (
            chunk[:, :, -1] if field == "close" else op[field](chunk[:, :, -2], chunk[:, :, -1])
        )
        out[field] = z.reshape(len(x), 240)
    return out


def _minutes(db, archives, frame, year):
    _source(db, archives, "minute_bars", year)
    db.register(
        "event_keys", frame[SOURCE_KEYS].assign(seq=np.arange(len(frame), dtype=np.int32))
    )
    try:
        data = db.sql("""
            SELECT k.seq,(epoch(m.bar_time)-epoch(m.trade_date)+28800) AS second,
                (epoch(m.event_available_at)-epoch(m.trade_date)+28800) AS visible,
                m.high,m.low,m.close,m.volume,m.amount
            FROM minute_bars m LEFT JOIN event_keys k USING(trade_date,instrument_id)
            ORDER BY k.seq,m.bar_time
        """).fetchnumpy()
    finally:
        db.unregister("event_keys")
    require(
        not any(np.ma.is_masked(v) for v in data.values()), "Unmatched or null minute print"
    )
    lengths = np.bincount(data.pop("seq"), minlength=len(frame))
    require(np.isin(lengths, (240, 242)).all(), "Missing minute group")
    offsets = lengths.cumsum() - lengths
    chunks = []
    for clock in (CLOCK, EXTENDED):
        idx = np.flatnonzero(lengths == len(clock))
        if len(idx) == 0:
            continue
        pos = offsets[idx, None] + np.arange(len(clock))
        grid = {k: v[pos] for k, v in data.items()}
        require((grid.pop("second") == clock * 60).all(), "Minute clock mismatch")
        visible = grid.pop("visible")
        require(((visible >= clock * 60) & (visible <= 15 * 3600)).all(), "Minute availability")
        if len(clock) == 242:
            grid = _fold(grid)
        result = aggregate(frame.iloc[idx][["open", "pre_close", "limit_up"]], grid)
        result["_vol"] = grid["volume"].sum(axis=1)
        result["_amt"] = grid["amount"].sum(axis=1)
        result["_price"] = grid["close"][:, -1]
        chunks.append(result)
    return pd.concat(chunks).sort_index(), int((lengths == 242).sum())


def build(daily, archives):
    """Return a development frame and a path-free audit. No external calls or cache."""
    pieces = []
    years = []
    with duckdb.connect(":memory:") as db:
        db.execute("SET threads=6")
        for year in range(START.year, DEV_END.year + 1):
            frame = _events(db, daily, archives, year)
            minute, extra = _minutes(db, archives, frame, year)
            f = frame.join(minute, validate="one_to_one")
            f["tradable"], f["target"], f["matured_on"] = targets(f)
            eligible, absent = db.execute(
                """
                SELECT count(*),count(*) FILTER(WHERE s.instrument_id IS NULL)
                FROM daily_raw d LEFT JOIN selection s USING(trade_date,instrument_id)
                WHERE year(d.trade_date)=? AND NOT d.paused AND d.volume>0 AND d.amount>0
                AND d.limit_up>0 AND d.close>0 AND abs(d.close-d.limit_up)<=?
            """,
                [year, TOL],
            ).fetchone()
            years.append(
                {
                    "year": year,
                    "rows": len(f),
                    "sessions": int(f.trade_date.nunique()),
                    "minute_rows": 240 * len(f) + 2 * extra,
                    "endpoint_groups": extra,
                    "eligible_daily_closes": eligible,
                    "without_minute_archive": absent,
                    "tradable": int(f.tradable.sum()),
                    "no_maturity": int(f.matured_on.isna().sum()),
                    "volume_diff_over_0.1pct": int((abs(f._vol / f.volume - 1) > 0.001).sum()),
                    "amount_diff_over_0.1pct": int((abs(f._amt / f.amount - 1) > 0.001).sum()),
                    "close_diff_over_half_tick": int((abs(f._price - f.close) > TOL).sum()),
                    "missing": {k: int(v) for k, v in f[FEATURES].isna().sum().items() if v},
                }
            )
            pieces.append(f[SOURCE_KEYS + FEATURES + ["tradable", "target", "matured_on"]])
    out = pd.concat(pieces, ignore_index=True).rename(columns={"trade_date": "date"})
    out["date"] = out.date.astype("datetime64[ns]")
    require(
        not out.duplicated(KEYS).any() and out.date.dt.date.between(START, DEV_END).all(),
        "Panel bounds",
    )
    require(not np.isinf(out[FEATURES].to_numpy(float)).any(), "Infinite feature")
    require(out.target.notna().equals(out.tradable), "Target availability")
    return out, {
        "first": str(out.date.min().date()),
        "last": str(out.date.max().date()),
        "rows": len(out),
        "sessions": int(out.date.nunique()),
        "instruments": int(out.instrument_id.nunique()),
        "tradable": int(out.tradable.sum()),
        "minute_rows": sum(y["minute_rows"] for y in years),
        "training_end": str(TRAIN_END),
        "development_end": str(DEV_END),
        "years": years,
        "population": "Archived upper-limit closing events including repeated dates, no imputation.",
        "session": "240 local minutes. Extra endpoint prints merged into the previous session bin.",
        "target": "Adjusted close T+2 * 0.9995 / (adjusted open T+1 * 1.0005) - 1. Consecutive exchange sessions, no split crossing.",
        "mask": "Active volume, no suspension T through T+2, exclude next-session all-OHLC upper lock. Evaluation only.",
        "visibility": "Minute event availability by local session close. Turnover available by trade date. Archived revisions cannot establish historical publication vintages.",
    }


def write(directory, panel, audit):
    """Save the verified development-only dataset and a file digest for local reuse."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / "dev.parquet"
    require(
        panel.date.max().date() <= DEV_END
        and panel.matured_on.dropna().le(pd.Timestamp(DEV_END)).all(),
        "Development output",
    )
    panel.to_parquet(target, index=False, compression="zstd")
    audit = dict(audit, sha256=sha256(target.read_bytes()).hexdigest())
    for name, data in [("schema.json", schema()), ("audit.json", audit)]:
        (directory / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
