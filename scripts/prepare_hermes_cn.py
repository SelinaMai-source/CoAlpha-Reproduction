"""Build an alternate China Qlib provider from authorized Hermes and ZyQuant snapshots."""
import argparse
from datetime import date, datetime, timezone
from io import StringIO
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from coalpha.data import OHLCV
from coalpha.state import file_hash, write
from inspect_hermes_indices import connect, read_query

INDEX = {1782: ("csi300", "SH000300"), 2103: ("csi500", "SH000905")}
FIRST = date(2010, 1, 1)
LAST = date(2025, 4, 30)
MEMBERS = """SELECT INDEX_ID, CONS_ID, INTO_DATE, OUT_DATE, UPDATE_TIME
FROM (SELECT * FROM hermes.idx_cons_csi WHERE INDEX_ID IN (1782,2103)
      ORDER BY ID, _version DESC LIMIT 1 BY ID)
WHERE _is_deleted=0 AND INTO_DATE <= '2025-04-30'
AND (OUT_DATE IS NULL OR OUT_DATE >= '2010-01-01')
FORMAT TSVWithNames"""
SECURITIES = """SELECT SECURITY_ID, TICKER_SYMBOL, EXCHANGE_CD
FROM (SELECT * FROM hermes.md_security WHERE EXCHANGE_CD IN ('XSHG','XSHE')
      ORDER BY SECURITY_ID, _version DESC LIMIT 1 BY SECURITY_ID)
WHERE _is_deleted=0
FORMAT TSVWithNames"""
BENCHMARKS = """SELECT INDEX_ID, TRADE_DATE, OPEN_INDEX, HIGHEST_INDEX, LOWEST_INDEX, CLOSE_INDEX, TURNOVER_VOL
FROM (SELECT * FROM hermes.mkt_idxd_csi WHERE INDEX_ID IN (1782,2103)
      AND TRADE_DATE BETWEEN '2010-01-01' AND '2025-04-30'
      ORDER BY INDEX_ID,TRADE_DATE,_version DESC LIMIT 1 BY INDEX_ID,TRADE_DATE)
WHERE _is_deleted=0 FORMAT TSVWithNames"""


def query(config, sql, destination):
    result = read_query(config, sql)
    destination.write_text(result, encoding="utf-8")
    return pd.read_csv(StringIO(result), sep="\t", na_values=[r"\N"], dtype={"TICKER_SYMBOL": str})


def qlib_name(symbol):
    ticker, exchange = symbol.split(".")
    return {"XSHG": "SH", "XSHE": "SZ"}[exchange] + ticker


def dump_feature(root, symbol, frame, calendar):
    positions = calendar.get_indexer(frame.date)
    if not len(positions) or (positions < 0).any() or len(set(positions)) != len(positions):
        raise ValueError("Feature quotes are not calendar-aligned")
    lo, hi = positions.min(), positions.max()
    frame = frame.set_index("date").reindex(calendar[lo:hi+1])
    destination = root / "features" / symbol.lower()
    destination.mkdir(parents=True, exist_ok=True)
    for field in (*OHLCV, "factor", "paused"):
        values = np.r_[lo, frame[field].to_numpy(dtype=float)].astype("<f4")
        values.tofile(destination / f"{field}.day.bin")
    return str(calendar[lo].date()), str(calendar[hi].date())


def lines(path, rows):
    path.write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))


def build(snapshot_path, config_path, cache, destination, *, vendor_cache=None):
    from zyquant import DataSnapshot, __version__

    if vendor_cache is None:
        config = connect(config_path)
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        cache = vendor_cache
    dest = {
        "members": cache / "hermes-csi-membership.tsv", "securities": cache / "hermes-csi-securities.tsv",
        "benchmarks": cache / "hermes-csi-index-prices.tsv",
    }
    if vendor_cache is None:
        member, security, index = (query(config, sql, dest[name]) for name, sql in
                                   (("members", MEMBERS), ("securities", SECURITIES), ("benchmarks", BENCHMARKS)))
    else:
        member, security, index = (pd.read_csv(dest[name], sep="\t", na_values=[r"\N"], dtype={"TICKER_SYMBOL": str})
                                   for name in ("members", "securities", "benchmarks"))
    member = member.merge(security, left_on="CONS_ID", right_on="SECURITY_ID", how="left", validate="many_to_one")
    if member.TICKER_SYMBOL.isna().any():
        raise ValueError("Historical constituents without a verified security map")
    member["instrument_id"] = member.TICKER_SYMBOL + "." + member.EXCHANGE_CD
    member["start"] = pd.to_datetime(member.INTO_DATE)
    member["stop"] = pd.to_datetime(member.OUT_DATE)
    s = DataSnapshot(snapshot_path, verify_hashes=False)
    universe = sorted(member.instrument_id.unique())
    raw = s.raw_bars(FIRST, LAST, universe, fields=["volume", "paused"], cutoff=LAST)
    adjusted = s.post_adjusted_bars(FIRST, LAST, universe,
                                    fields=["open_post", "high_post", "low_post", "close_post", "adjustment_factor"],
                                    cutoff=LAST)
    quotes = raw.merge(adjusted, on=["trade_date", "instrument_id"], validate="one_to_one", how="left")
    quotes = quotes.rename(columns={"trade_date": "date", "adjustment_factor": "factor"} |
                          {name + "_post": name for name in OHLCV if name != "volume"})
    quotes["date"] = pd.to_datetime(quotes.date)
    valid = ~quotes.paused & quotes.factor.gt(0)
    quotes.loc[~valid, [*OHLCV, "factor"]] = np.nan
    quotes.loc[valid, "volume"] /= quotes.loc[valid, "factor"]
    calendar = pd.DatetimeIndex(pd.to_datetime(s.table(
        "trade_calendar", start=FIRST, end=LAST, cutoff=LAST, fields=["trade_date"]).trade_date)).unique().sort_values()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("Destination already exists; use a new dataset version when rebuilding")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        provider = Path(tmp) / "provider"
        for child in ("calendars", "instruments", "features"):
            (provider / child).mkdir(parents=True)
        lines(provider / "calendars/day.txt", [(d.date(),) for d in calendar])
        all_rows = []
        for instrument, frame in quotes.groupby("instrument_id", sort=True):
            symbol = qlib_name(instrument)
            start, stop = dump_feature(provider, symbol, frame, calendar)
            all_rows.append((symbol, start, stop))
        absent = set(universe) - set(quotes.instrument_id.unique())
        if absent:
            raise ValueError(f"Historical constituents without price history: {len(absent)}")
        for index_id, (universe_name, benchmark) in INDEX.items():
            group = member.loc[member.INDEX_ID.eq(index_id)].sort_values(["instrument_id", "start"])
            members = []
            counts = np.zeros(len(calendar), dtype=int)
            for row in group.itertuples(index=False):
                # OUT_DATE is the effective removal. Qlib's end is inclusive.
                start = calendar.searchsorted(row.start)
                stop = calendar.searchsorted(row.stop) if pd.notna(row.stop) else len(calendar)
                if start < stop:
                    counts[start:stop] += 1
                    members.append((qlib_name(row.instrument_id), calendar[start].date(), calendar[stop-1].date()))
            if (counts[(calendar >= "2011-01-01") & (calendar <= "2024-12-01")] < 100).any():
                raise ValueError(f"Historical membership coverage is short for {universe_name}")
            lines(provider / f"instruments/{universe_name}.txt", sorted(set(members)))
            bk = index.loc[index.INDEX_ID.eq(index_id)].rename(columns={
                "TRADE_DATE": "date", "OPEN_INDEX": "open", "HIGHEST_INDEX": "high", "LOWEST_INDEX": "low",
                "CLOSE_INDEX": "close", "TURNOVER_VOL": "volume"})
            bk["date"] = pd.to_datetime(bk.date)
            bk = bk.loc[bk.date.isin(calendar)].copy()
            bk["factor"] = 1.
            bk["paused"] = False
            start, stop = dump_feature(provider, benchmark, bk, calendar)
            all_rows.append((benchmark, start, stop))
        lines(provider / "instruments/all.txt", sorted(all_rows))
        write(provider / "provenance.json", {
            "classification": "PROJECT_EXTENSION", "zyquant": __version__,
            "source_vintage_utc": datetime.now(timezone.utc).isoformat(),
            "snapshot": snapshot_path.name, "snapshot_manifest_sha256": file_hash(snapshot_path / "manifest.json"),
            "vendor_extract_sha256": {name: file_hash(path) for name, path in dest.items()},
            "vendor_extract_mode": "archived" if vendor_cache else "queried",
            "queries": {"members": MEMBERS, "securities": SECURITIES, "benchmarks": BENCHMARKS},
            "member_availability": "Historical effective intervals from latest vendor revision; publication-level PIT unverified",
            "price_adjustment": "Snapshot posterior adjusted OHLC, inverse-adjusted share volume, paused masked",
            "calendar_first_last": [str(calendar[0].date()), str(calendar[-1].date())],
            "instruments": len(universe), "bars": len(quotes),
        })
        shutil.move(provider, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--config", type=Path, default=Path.home() / ".config/hermes.env")
    parser.add_argument("--vendor-cache", type=Path, help="Reuse the three archived Hermes TSV extracts")
    args = parser.parse_args()
    build(args.snapshot, args.config, args.destination.parent / "source-cache", args.destination,
          vendor_cache=args.vendor_cache)


if __name__ == "__main__":
    main()
