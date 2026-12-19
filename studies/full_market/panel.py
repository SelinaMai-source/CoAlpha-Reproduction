"""Build a time-bounded equity research panel from a local daily snapshot.

No data source is auto-discovered. A later replay requires a separate freeze
receipt and carries only public price, activity and capitalization inputs.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUTPUT = Path(__file__).resolve().parents[2] / ".local" / "full_market"
START = date(2016, 1, 1)
SPLIT = date(2021, 12, 31)
END = date(2023, 12, 31)
REPLAY_END = date(2026, 7, 24)
KEY = ["date", "instrument_id"]
PRICES = ["open", "high", "low", "close"]
INPUTS = [*PRICES, "volume", "amount", "turnover", "float_cap"]
BASIC = KEY + INPUTS
HORIZONS = (5, 10)
FIELDS = BASIC + ["tradable", *[f"target_{h}" for h in HORIZONS]]
TICK = 0.005


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def part(root, table, columns, lo, hi, visible=False):
    # Enumerate only physical partitions in scope. Do not scan the dataset
    # root, even for schema inference. The final month is also row-filtered.
    base = root / table / f"year={lo.year}"
    files = []
    if table == "trade_calendar":
        files = sorted(base.glob("*.parquet"))
    else:
        for month in range(lo.month, hi.month + 1):
            parts = sorted((base / f"month={month:02d}").glob("*.parquet"))
            check(bool(parts), f"Missing partition for {table} {lo.year}-{month:02d}")
            files.extend(parts)
    check(lo.year == hi.year and files, f"Missing year for {table}")
    filters = [("trade_date", ">=", lo), ("trade_date", "<=", hi)]
    if visible:
        filters.append(("available_at", "<=", hi))
    x = pq.read_table(
        files, columns=["trade_date", *columns], filters=filters, partitioning=None
    )
    f = x.to_pandas(date_as_object=False).rename(columns={"trade_date": "date"})
    f["date"] = f.date.astype("datetime64[ns]")
    check(f.date.between(pd.Timestamp(lo), pd.Timestamp(hi)).all(), "Partition escaped cutoff")
    return f


def reference(root, table, columns, clocks):
    # Delisting dates, final names and future interval endpoints are not projected.
    paths = sorted((root / table).glob("*.parquet"))
    x = pq.read_table(
        paths, columns=columns, filters=[(c, "<=", END) for c in clocks], partitioning=None
    )
    return x.to_pandas(date_as_object=False)


def restrictions(root):
    stocks = reference(
        root, "instruments", ["instrument_id", "list_date", "asset_type"], ["list_date"]
    )
    stocks = stocks[stocks.asset_type.eq("stock")].set_index(
        "instrument_id", verify_integrity=True
    )
    anniversaries = stocks.list_date + pd.DateOffset(years=1)
    events = reference(
        root,
        "special_treatment",
        ["instrument_id", "name", "state_code", "effective_from", "known_at"],
        ["effective_from", "known_at"],
    )
    return anniversaries, events


def restricted(keys, events):
    # A new state becomes usable on the later of the notice and effective days.
    # A later end date is never required. State 1 restores normal trading.
    e = events.copy()
    e["date"] = e[["effective_from", "known_at"]].max(axis=1).astype("datetime64[ns]")
    e["restricted"] = e.state_code.ne(1) | e.name.fillna("").str.contains("ST|退", case=False)
    e = e.sort_values(["date", "instrument_id", "effective_from"], kind="stable")
    m = pd.merge_asof(
        keys[KEY], e[KEY + ["restricted"]], on="date", by="instrument_id", direction="backward"
    )
    return m.restricted.eq(True).fillna(False).to_numpy(dtype=bool)


def within_session(frame):
    high, low = frame.high, frame.low
    flat = high.sub(low).abs().lt(TICK)
    up = frame.limit_up.gt(0) & high.sub(frame.limit_up).abs().le(TICK)
    down = frame.limit_down.gt(0) & low.sub(frame.limit_down).abs().le(TICK)
    return flat & (up | down)


def prepare(root, lo, hi, restriction_data):
    dev = restriction_data is not None
    attrs = ["instrument_id", *PRICES, "amount", "volume", "paused", "limit_up", "limit_down"]
    raw = part(root, "daily_raw", attrs, lo, hi)
    val = part(
        root,
        "daily_valuation",
        ["instrument_id", "turnover_rate", "circulating_market_cap", "available_at"],
        lo,
        hi,
        visible=True,
    )
    val = val.loc[
        val.available_at.le(val.date),
        ["date", "instrument_id", "turnover_rate", "circulating_market_cap"],
    ]
    val = val.rename(
        columns={"turnover_rate": "turnover", "circulating_market_cap": "float_cap"}
    )
    frame = raw.merge(val, on=KEY, how="left", validate="one_to_one")
    del raw, val
    if dev:
        post = part(
            root,
            "daily_post_adjusted",
            ["instrument_id", "open_post", "adjustment_factor"],
            lo,
            hi,
        )
        frame = frame.merge(post, on=KEY, how="left", validate="one_to_one")
        del post
    frame = frame.sort_values(KEY, ignore_index=True)
    check(not frame[KEY].isna().any().any(), "Null market key")
    for name in INPUTS:
        v = frame[name].astype(float)
        valid = v.ge(0) if name in {"volume", "amount", "turnover"} else v.gt(0)
        frame[name] = v.where(valid & np.isfinite(v))
    active = frame.paused.eq(False) & frame.volume.gt(0) & frame.amount.gt(0)
    vwap = frame.amount / frame.volume
    in_range = vwap.between(frame.low - 0.01, frame.high + 0.01)
    audit = {
        "rows": len(frame),
        "symbols": frame.instrument_id.nunique(),
        "days": frame.date.nunique(),
        "positive_trading_rows": int(active.sum()),
        "vwap_outside_bar": int((active & ~in_range).sum()),
        "missing": {col: int(frame[col].isna().sum()) for col in INPUTS},
    }
    if not dev:
        return frame[BASIC], audit
    age, events = restriction_data
    anniversary = frame.instrument_id.map(age)
    seasoned = frame.date.ge(anniversary)
    flagged = restricted(frame, events)
    flat = within_session(frame)
    good = frame[PRICES].notna().all(axis=1) & frame.low.le(frame.high)
    frame["tradable"] = active & good & seasoned & ~flagged & ~flat
    # Price targets use a multiplicative adjustment at each endpoint. A fixed
    # per-security scale cancels. Neither adjusted prices nor future availability
    # enter the feature columns or the closing-time eligibility decision.
    adjusted = frame.open * frame.adjustment_factor
    mismatch = adjusted.sub(frame.open_post).abs().gt(0.0051)
    usable = (
        frame.paused.eq(False)
        & adjusted.gt(0)
        & np.isfinite(adjusted)
        & frame.open_post.gt(0)
        & ~mismatch
    )
    blocked_buy = frame.limit_up.gt(0) & frame.open.ge(frame.limit_up - TICK)
    blocked_sell = frame.limit_down.gt(0) & frame.open.le(frame.limit_down + TICK)
    frame["_entry"] = adjusted.where(usable & ~blocked_buy)
    frame["_exit"] = adjusted.where(usable & ~blocked_sell)
    audit.update(
        unmatched_listing=int(anniversary.isna().sum()),
        under_one_year=int((~seasoned & anniversary.notna()).sum()),
        restricted=int(flagged.sum()),
        paused_or_inactive=int((~active).sum()),
        one_price_limit=int(flat.sum()),
        eligible=int(frame.tradable.sum()),
        adjustment_disagreements=int((active & mismatch).sum()),
        absent_adjustment=int((active & adjusted.isna()).sum()),
        open_limit_buy=int(blocked_buy.sum()),
        open_limit_sell=int(blocked_sell.sum()),
    )
    return frame[BASIC + ["tradable", "_entry", "_exit"]], audit


def attach_targets(frame, calendar):
    """Look up exact exchange sessions rather than advancing by observed rows."""
    check(calendar.is_unique and calendar.is_monotonic_increasing, "Invalid trading calendar")
    day = calendar.get_indexer(frame.date)
    sym, ids = pd.factorize(frame.instrument_id)
    check(
        day.min() >= 0 and sym.min() >= 0 and not frame.duplicated(KEY).any(), "Unkeyed price"
    )
    shape = (len(calendar) + max(HORIZONS) + 1, len(ids))
    lookup = np.full(shape, np.nan)
    lookup[day, sym] = frame.pop("_entry").to_numpy()
    buy = lookup[day + 1, sym]
    lookup[day, sym] = frame.pop("_exit").to_numpy()
    train_end = calendar.searchsorted(pd.Timestamp(SPLIT), side="right")
    for h in HORIZONS:
        exit_day = day + h + 1
        valid = (exit_day < len(calendar)) & ((day >= train_end) | (exit_day < train_end))
        valid &= frame.tradable.to_numpy()
        ret = lookup[exit_day, sym] / buy - 1
        frame[f"target_{h}"] = np.where(valid & np.isfinite(ret), ret, np.nan)
    return frame


def replay_authorized(freeze, artifact):
    check(
        freeze is not None and artifact.is_file(), "Replay requires a frozen development panel"
    )
    obj = json.loads(freeze.read_text())
    check(
        obj.get("frozen") is True and obj.get("development_sha256") == fingerprint(artifact),
        "Unverified development freeze",
    )


def save(frame, path, expected):
    check(list(frame) == expected, "Column contract")
    check(
        frame.date.is_monotonic_increasing and not frame.duplicated(KEY).any(),
        "Unordered panel",
    )
    tmp = path.with_suffix(".building")
    frame.to_parquet(
        tmp, index=False, engine="pyarrow", compression="zstd", row_group_size=131072
    )
    check(
        pq.ParquetFile(tmp).metadata.num_rows == len(frame)
        and pq.read_schema(tmp).names == expected,
        "Output schema or size mismatch",
    )
    tmp.replace(path)


def check_overlap(development, replay):
    prior = pq.ParquetFile(development)
    cursor = 0
    for batch in prior.iter_batches(columns=BASIC, batch_size=131072):
        actual = replay.iloc[cursor : cursor + len(batch)].reset_index(drop=True)
        pd.testing.assert_frame_equal(batch.to_pandas(), actual, check_exact=True)
        cursor += len(batch)
    check(cursor == int(replay.date.le(pd.Timestamp(END)).sum()), "Different overlap coverage")
    return cursor


def build(root, *, replay=False, freeze=None):
    development = OUTPUT / "development.parquet"
    if replay:
        replay_authorized(freeze, development)
    else:
        check(freeze is None, "Unexpected freeze in development")
    OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    end = REPLAY_END if replay else END
    name = "replay" if replay else "development"
    destination = OUTPUT / (name + ".parquet")
    eligibility = None if replay else restrictions(root)
    frames = []
    days = []
    annual = {}
    for year in range(START.year, end.year + 1):
        lo, hi = date(year, 1, 1), min(date(year, 12, 31), end)
        raw, annual[str(year)] = prepare(root, lo, hi, eligibility)
        if not replay:
            market = part(root, "trade_calendar", ["exchange"], lo, hi)
            dates = pd.DatetimeIndex(
                market.loc[market.exchange.isin(["XSHG", "XSHE"]), "date"].unique()
            ).sort_values()
            days.extend(dates)
        frames.append(raw)
        print(year, len(raw), flush=True)
    data = pd.concat(frames, ignore_index=True)
    del frames
    if not replay:
        data = attach_targets(data, pd.DatetimeIndex(days))
    check(
        data.date.min() >= pd.Timestamp(START) and data.date.max() <= pd.Timestamp(end),
        "Output dates",
    )
    audit = {
        "mode": name,
        "first": str(data.date.min().date()),
        "last": str(data.date.max().date()),
        "rows": len(data),
        "symbols": data.instrument_id.nunique(),
        "dates": data.date.nunique(),
        "annual": annual,
        "inputs": INPUTS,
        "units": {
            "prices": "unadjusted CNY per share",
            "volume": "shares",
            "amount": "CNY",
            "turnover": "dimensionless fraction, not percent",
            "float_cap": "circulating market capitalization in CNY",
        },
        "source": "Local daily stock snapshot. No current-listed universe filter or imputation.",
        "missing": "Invalid inputs remain null. Supplied paused observations are retained for history. No rows are synthesized.",
    }
    if replay:
        audit["identical_overlap_rows"] = check_overlap(development, data)
    else:
        audit["eligible"] = int(data.tradable.sum())
        audit["targets"] = {str(h): int(data[f"target_{h}"].notna().sum()) for h in HORIZONS}
        audit["mask"] = (
            "Close-time active prices, one full calendar year since listing, known normal status and no one-price limit. Exclusions overlap."
        )
        audit["label"] = (
            "Gross adjusted open return. Enter next market session and exit 5 or 10 sessions later. Block unavailable opens, upper-limit buys and lower-limit sells. No extension, costs or cross-split observations."
        )
        audit["split"] = str(SPLIT)
        audit["limitations"] = (
            "Archive event dates support point-in-time filtering but do not prove intraday delivery or eliminate retrospective vendor corrections."
        )
        for year, part_frame in data.groupby(data.date.dt.year):
            annual[str(year)]["targets"] = {
                str(h): int(part_frame[f"target_{h}"].notna().sum()) for h in HORIZONS
            }
    save(data, destination, BASIC if replay else FIELDS)
    audit["sha256"] = fingerprint(destination)
    (OUTPUT / (name + "_audit.json")).write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )
    print(
        audit["rows"], audit.get("eligible"), audit.get("targets"), audit["sha256"], flush=True
    )
    return audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--freeze", type=Path)
    args = cli.parse_args()
    build(args.source_root, replay=args.replay, freeze=args.freeze)


if __name__ == "__main__":
    main()
