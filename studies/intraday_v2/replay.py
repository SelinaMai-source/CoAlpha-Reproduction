"""Build the unlabelled extension of a nonempty, frozen intraday library.

Run from the project root with python -m studies.intraday_v2.replay
--daily DAILY --minutes ARCHIVE_A ARCHIVE_B --output REPLAY.parquet.
The development builder and its date limits remain independent of this command.
"""

from __future__ import annotations

import argparse
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from coalpha import micro_panel as micro
from coalpha.micro_panel import require

from studies.intraday import panel as archive

START = date(2018, 1, 2)
END = date(2026, 7, 24)
COLUMNS = micro.KEYS + micro.FEATURES
DEV = Path(".local/micro_v2/dev.parquet")


def _authorize(dev):
    from .evaluate import PANEL, frozen_library

    require(dev.samefile(PANEL), "Expected the registered development panel")
    _, definitions, _ = frozen_library()
    require(bool(definitions), "No frozen factors to replay")


def _minutes(db, frame):
    """Resolve the session grid in key order and use the development calculations."""
    keys = frame[micro.SOURCE_KEYS].assign(seq=np.arange(len(frame), dtype=np.int32))
    db.register("event_keys", keys)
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
    require(not any(np.ma.is_masked(v) for v in data.values()), "Unmatched or null print")
    lengths = np.bincount(data.pop("seq"), minlength=len(frame))
    require(np.isin(lengths, (240, 242)).all(), "Incomplete minute grid")
    offsets = lengths.cumsum() - lengths
    parts = []
    for clock in (micro.CLOCK, micro.EXTENDED):
        idx = np.flatnonzero(lengths == len(clock))
        if not len(idx):
            continue
        pos = offsets[idx, None] + np.arange(len(clock))
        grid = {key: values[pos] for key, values in data.items()}
        require((grid.pop("second") == clock * 60).all(), "Minute clock mismatch")
        visible = grid.pop("visible")
        require(((visible >= clock * 60) & (visible <= 15 * 3600)).all(), "Minute availability")
        if len(clock) == 242:
            grid = micro._fold(grid)
        parts.append(micro.aggregate(frame.iloc[idx][["open", "pre_close", "limit_up"]], grid))
    return pd.concat(parts).sort_index()


def _year(db, daily, minutes, year):
    require(START.year <= year <= END.year, "Year outside replay")
    end = min(date(year, 12, 31), END)
    # replay=True suppresses all next-session joins and adjusted-price partitions.
    frame = archive._events(db, daily, minutes, year, end, replay=True)
    require(
        frame.trade_date.dt.date.between(max(date(year, 1, 1), START), end).all(),
        "Event outside replay period",
    )
    # The new timing field needs the same session's reference close.
    ref = db.sql("""
        SELECT s.trade_date,s.instrument_id,d.pre_close
        FROM selection s LEFT JOIN daily_raw d USING(trade_date,instrument_id)
    """).df()
    frame = frame.merge(ref, how="left", on=micro.SOURCE_KEYS, validate="one_to_one")
    archive._source(db, minutes, "minute_bars", year, end, carry=False)
    frame = frame.join(_minutes(db, frame), validate="one_to_one")
    out = frame[micro.SOURCE_KEYS + micro.FEATURES].rename(columns={"trade_date": "date"})
    out["date"] = out.date.astype("datetime64[ns]")
    require(not np.isinf(out[micro.FEATURES].to_numpy(float)).any(), "Infinite feature")
    return out.sort_values(micro.KEYS, ignore_index=True)


def _same_prefix(panel, reference):
    prefix = panel.loc[panel.date.le(pd.Timestamp(micro.DEV_END))].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix, reference, check_exact=True)


def build(daily, minutes, dev, output):
    """Verify the full development prefix before opening any later partitions."""
    if output.exists() or output.is_symlink():
        raise FileExistsError("Refuse to replace existing replay output")
    _authorize(dev)
    reference = pd.read_parquet(dev, columns=COLUMNS).sort_values(micro.KEYS, ignore_index=True)
    pieces = []
    with duckdb.connect(":memory:") as db:
        db.execute("SET threads=6")
        for year in range(START.year, END.year + 1):
            pieces.append(_year(db, daily, minutes, year))
            if year == micro.DEV_END.year:
                _same_prefix(pd.concat(pieces, ignore_index=True), reference)
    panel = pd.concat(pieces, ignore_index=True)
    require(
        list(panel) == COLUMNS
        and not panel.duplicated(micro.KEYS).any()
        and not panel[micro.KEYS].isna().any().any()
        and pd.MultiIndex.from_frame(panel[micro.KEYS]).is_monotonic_increasing
        and panel.date.min() == pd.Timestamp(START)
        and panel.date.max() == pd.Timestamp(END),
        "Incomplete or invalid replay panel",
    )
    _same_prefix(panel, reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        path = Path(stage) / "verified.parquet"
        panel.to_parquet(path, index=False, compression="zstd")
        pd.testing.assert_frame_equal(panel, pd.read_parquet(path), check_exact=True)
        os.link(path, output)
    return {"rows": len(panel), "prefix": len(reference), "fields": len(micro.FEATURES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--minutes", type=Path, nargs="+", required=True)
    parser.add_argument("--dev", type=Path, default=DEV)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.daily, args.minutes, args.dev, args.output))


if __name__ == "__main__":
    main()
