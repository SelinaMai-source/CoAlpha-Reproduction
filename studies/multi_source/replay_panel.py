"""Build selected input columns only after the development verdict is committed."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import duckdb
import pandas as pd
from coalpha.micro_panel import require
from coalpha.state import file_hash, freeze, read
from studies.intraday_v2.mine import check_boundary
from studies.simple_head.panel import history

from .panel import BASE, END, FIELDS, KEYS, ROOT, START, WORK, enrich, sources

REPLAY_PATH = ROOT / ".local/multi_source_replay/replay.parquet"
LAST = "2026-07-24"
LOCK = "studies/multi_source/evidence/frozen.json"


def authorize(local, published):
    selected = local["selected"]
    require(selected and selected == published["selected"], "No committed selection")
    known = {field for group in FIELDS.values() for field in group}
    requested = set()
    for item in selected:
        require(
            bool(re.fullmatch("[a-f0-9]{64}", item["id"]))
            and item["short_id"] == item["id"][:8]
            and item["expected_sign"] in (-1, 1)
            and item["fields"]
            and set(item["fields"]) <= known,
            "Invalid frozen proposal or unauthorized field",
        )
        requested.update(item["fields"])
    return sorted(requested)


def directional(db, archives, year, keys, cutoff):
    paths = [
        str(p)
        for root in archives
        for p in sorted((root / "minute_bars").glob(f"trade_date={year}-*/*.parquet"))
        if p.parent.name.split("=")[1] <= cutoff
    ]
    require(paths, "Missing minute partition")
    db.read_parquet(paths, hive_partitioning=False).filter(
        f"trade_date BETWEEN date '{year}-01-01' AND date '{cutoff}'"
    ).create_view("bars", replace=True)
    db.register("eligibles", keys[KEYS])
    values = db.sql("""
        WITH observed AS (
          SELECT m.trade_date AS date,m.instrument_id,bar_time,m.close,m.volume,m.amount,
            (epoch(m.bar_time)-epoch(m.trade_date)+28800)/60 AS tick,
            (epoch(m.event_available_at)-epoch(m.trade_date)+28800)/60 AS seen
          FROM bars m SEMI JOIN eligibles e ON e.date=m.trade_date AND e.instrument_id=m.instrument_id
        ), bins AS (
          SELECT date,instrument_id,CASE WHEN tick IN (690,900) THEN tick-1 ELSE tick END AS slot,
                 arg_max(close,bar_time) AS px,sum(amount) AS amt,sum(volume) AS vol,
                 bool_and(seen IS NOT NULL AND seen BETWEEN tick AND 900) AS timely
          FROM observed GROUP BY 1,2,3
        ), changes AS (
          SELECT b.*,coalesce(lag(px) OVER (PARTITION BY b.date,b.instrument_id ORDER BY slot),d.open) AS earlier
          FROM bins b JOIN daily_raw d ON d.trade_date=b.date AND d.instrument_id=b.instrument_id
        )
        SELECT date,instrument_id,count(*) AS n,bool_and(timely) AS ok,
          sum(if(px>earlier,amt,0)) AS up_min_amount,sum(if(px<earlier,amt,0)) AS down_min_amount,
          sum(if(px>earlier,vol,0)) AS up_min_volume,sum(if(px<earlier,vol,0)) AS down_min_volume
        FROM changes GROUP BY 1,2 ORDER BY 1,2
    """).df()
    require(
        values.n.eq(240).all() and values.ok.all() and len(values) == len(keys),
        "Incomplete minutes",
    )
    values.date = values.date.astype("datetime64[ns]")
    return values[KEYS + list(BASE["B"])]


def extension(daily, archives, year, fields, cutoff):
    """No returns or tradability labels are used to create the replay population."""
    require(
        2018 <= year <= pd.Timestamp(cutoff).year and cutoff <= LAST, "Outside replay period"
    )
    with duckdb.connect(config={"threads": 4}) as db:
        db.execute("SET TimeZone='Asia/Shanghai'")
        sources(db, daily, year, cutoff)
        adjusted = [
            str(p)
            for y in (year - 1, year)
            for p in sorted((daily / "daily_post_adjusted" / f"year={y}").rglob("*.parquet"))
        ]
        db.read_parquet(adjusted, hive_partitioning=False).filter(
            f"trade_date BETWEEN date '{year - 1}-01-01' AND date '{cutoff}'"
        ).create_view("daily_post_adjusted")
        paths = [
            str(p)
            for root in archives
            for p in sorted((root / "selection" / f"year={year}").rglob("*.parquet"))
        ]
        candidates = (
            db.read_parquet(paths, hive_partitioning=False)
            .filter(f"trade_date BETWEEN date '{year}-01-01' AND date '{cutoff}'")
            .project("trade_date AS date,instrument_id")
            .df()
        )
        candidates.date = candidates.date.astype("datetime64[ns]")
        require(
            len(candidates) and not candidates.duplicated(KEYS).any(),
            "Missing or duplicate event keys",
        )
        panel = history(db, candidates)
        if set(fields) & set(BASE["B"]):
            minute = directional(db, archives, year, panel[KEYS], cutoff)
            panel = panel.merge(minute, on=KEYS, validate="one_to_one")
        if set(fields) - set(panel):
            panel = panel.merge(enrich(db, panel[KEYS]), on=KEYS, validate="one_to_one")
        require(
            len(panel) > 0
            and panel.date.dt.year.eq(year).all()
            and panel.date.le(cutoff).all(),
            "Bad extension dates",
        )
        return panel[KEYS + fields].sort_values(KEYS, ignore_index=True)


def prefix(fields):
    hashes = read(WORK / "inputs.json")["panels"]
    joined = None
    for channel, units in FIELDS.items():
        cols = sorted(set(fields) & set(units))
        if not cols:
            continue
        path = WORK / f"{channel}.parquet"
        check_boundary(path)
        require(file_hash(path) == hashes[channel], "Development panel changed")
        part = pd.read_parquet(path, columns=KEYS + cols)
        if joined is None:
            joined = part
        else:
            pd.testing.assert_frame_equal(joined[KEYS], part[KEYS])
            joined = joined.merge(part, on=KEYS, validate="one_to_one")
    require(
        len(joined) == 69434 and joined.date.between(START, END).all(),
        "Development population changed",
    )
    return joined[KEYS + fields]


def replay(daily, archives):
    frozen = read(WORK / "frozen.json")
    require(frozen.get("selected"), "No selected proposal. Replay remains closed.")
    committed = subprocess.check_output(["git", "show", "HEAD:" + LOCK], cwd=ROOT)
    fields = authorize(frozen, json.loads(committed))
    first = prefix(fields)
    # Recompute a complete overlap year before accessing later partitions.
    crossover = extension(daily, archives, 2023, fields, END)
    pd.testing.assert_frame_equal(
        first[first.date.dt.year.eq(2023)].reset_index(drop=True),
        crossover,
        check_dtype=False,
        atol=1e-10,
        rtol=1e-10,
    )
    pieces = [first] + [
        extension(daily, archives, year, fields, LAST) for year in range(2024, 2027)
    ]
    all_rows = pd.concat(pieces, ignore_index=True)
    require(
        not all_rows.duplicated(KEYS).any() and all_rows.date.max() == pd.Timestamp(LAST),
        "Incomplete replay",
    )
    REPLAY_PATH.parent.mkdir(exist_ok=True, parents=True)
    if not REPLAY_PATH.exists():
        all_rows.to_parquet(REPLAY_PATH, index=False)
        REPLAY_PATH.chmod(0o400)
    pd.testing.assert_frame_equal(
        all_rows, pd.read_parquet(REPLAY_PATH), atol=1e-14, rtol=1e-13
    )
    dest = REPLAY_PATH.with_name("replay_manifest.json")
    freeze(
        dest,
        {
            "fields": fields,
            "selected": [row["id"] for row in frozen["selected"]],
            "first": START,
            "last": LAST,
            "file": REPLAY_PATH.name,
            "sha256": file_hash(REPLAY_PATH),
            "rows": len(all_rows),
            "year_rows": {
                str(year): int(n)
                for year, n in all_rows.groupby(all_rows.date.dt.year).size().items()
            },
        },
    )
    dest.chmod(0o400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--minute", nargs="+", type=Path, required=True)
    options = parser.parse_args()
    replay(options.daily, options.minute)
