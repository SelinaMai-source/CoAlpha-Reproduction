"""Physically bounded multi-source panels with explicit publication and revision checks."""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from coalpha.micro_panel import require
from coalpha.state import file_hash, freeze, read
from studies.intraday_v2.mine import check_boundary
from studies.simple_head.panel import END, KEYS, LABELS, ROOT, START, validate
from studies.simple_head.panel import FIELDS as BASE
from studies.simple_head.panel import WORK as PRIOR

WORK = ROOT / ".local/multi_source_dev"
HISTORY = (
    "prev_close",
    "high_120",
    "low_120",
    "upper_120",
    "premium_120",
    "volume_60",
    "amount_60",
)
MARGIN = (
    "financing_buy_value",
    "financing_repayment_value",
    "financing_balance",
    "securities_lending_balance_volume",
)
FIELDS = {
    "A": {k: BASE["A"][k] for k in HISTORY},
    "B": {
        **BASE["B"],
        "industry_limit_count": "count of observable sector upper-limit closes",
        "industry_mean_return": "equal mean daily return of observable sector stocks, fraction",
        "industry_total_amount": "observable sector traded amount, CNY",
    },
    "C": {
        **{k: ("shares" if k.endswith("_volume") else "CNY") for k in MARGIN},
        "industry_margin_count": "number of observable sector margin records",
        "industry_financing_buy": "observable sector financing buys, CNY",
        "industry_financing_repayment": "observable sector financing repayments, CNY",
    },
    "V": {
        "free_float_market_cap": "free float capitalization, CNY",
        "turnover_rate": "daily turnover rate, fraction",
        "pe_percentile": "positive trailing PE market percentile, fraction",
        "pb_percentile": "positive PB market percentile, fraction",
    },
}
VISIBLE = {
    ch: {
        k: (
            "previous close"
            if ch == "A"
            else "session close"
            if k in BASE["B"]
            else "previous session, available by current Shanghai EOD"
            if ch in ("V", "C")
            else "current Shanghai EOD"
        )
        for k in fields
    }
    for ch, fields in FIELDS.items()
}
ENDPOINTS = ("daily_raw", "daily_margin", "daily_valuation", "trade_calendar")


def sources(db, daily, year, end):
    """Read only the requested annual partitions and immediately clip to the cutoff."""
    require(2018 <= year <= pd.Timestamp(end).year, "Outside requested history")
    for table in ENDPOINTS:
        files = [
            str(p)
            for y in (year - 1, year)
            for p in sorted((daily / table / f"year={y}").rglob("*.parquet"))
        ]
        db.read_parquet(files, hive_partitioning=False).filter(
            f"trade_date BETWEEN date '{year - 1}-01-01' AND date '{end}'"
        ).create_view(table, replace=True)
    # This table is an interval register. No vintage reconstructed under the newer taxonomy.
    db.read_parquet(str(daily / "industry_membership" / "*.parquet")).filter(
        f"classification='SW_L1:SW' AND effective_from<=date '{end}' AND known_at<=date '{end}'"
    ).create_view("members", replace=True)


def enrich(db, keys):
    """No label, order, future price or future membership is an input to feature construction."""
    db.register("events", keys[KEYS])
    db.execute("""
        CREATE OR REPLACE TEMP TABLE clock AS
        WITH sessions AS (
          SELECT trade_date,lag(trade_date) OVER (ORDER BY trade_date) AS prev
          FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
        )
        SELECT trade_date AS date,prev FROM sessions SEMI JOIN events ON trade_date=events.date
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE sectors AS
        WITH days AS (SELECT date FROM clock UNION SELECT prev FROM clock)
        SELECT d.date,m.instrument_id,m.industry_id FROM days d JOIN members m
          ON m.effective_from<=d.date AND (m.effective_to IS NULL OR d.date<m.effective_to)
          AND m.known_at<=d.date AND cast(m.source_updated_at AS DATE)<=d.date
    """)
    require(
        not db.sql(
            "SELECT 1 FROM sectors GROUP BY date,instrument_id HAVING count(*)>1 LIMIT 1"
        ).fetchall(),
        "Ambiguous sector",
    )
    db.execute("""
        CREATE OR REPLACE TEMP TABLE financing AS
        SELECT c.date,m.instrument_id,s.industry_id,m.financing_buy_value,m.financing_repayment_value,
               m.financing_balance,m.securities_lending_balance_volume
        FROM daily_margin m JOIN clock c ON c.prev=m.trade_date
        LEFT JOIN sectors s ON s.date=c.prev AND s.instrument_id=m.instrument_id
        WHERE m.available_at<=c.date AND cast(m.source_updated_at AS DATE)<=c.date
    """)
    df = db.sql("""
        WITH prices AS (
          SELECT s.date,s.industry_id,
            sum((abs(d.close-d.limit_up)<=0.005)::INT) AS industry_limit_count,
            avg(d.close/nullif(d.pre_close,0)-1) AS industry_mean_return,
            sum(d.amount) AS industry_total_amount
          FROM daily_raw d JOIN sectors s ON s.date=d.trade_date AND s.instrument_id=d.instrument_id
          JOIN clock c ON c.date=s.date
          WHERE NOT d.paused AND cast(d.source_updated_at AS DATE)<=s.date
          GROUP BY 1,2
        ), sector_margin AS (
          SELECT date,industry_id,count(*) AS industry_margin_count,
            sum(financing_buy_value) AS industry_financing_buy,
            sum(financing_repayment_value) AS industry_financing_repayment
          FROM financing WHERE financing_buy_value IS NOT NULL AND financing_repayment_value IS NOT NULL
          AND industry_id IS NOT NULL GROUP BY 1,2
        ), valuation AS (
          SELECT c.date,v.instrument_id,v.free_float_market_cap,v.turnover_rate,
                 CASE WHEN v.pe_ttm>0 THEN v.pe_ttm END AS pe,
                 CASE WHEN v.pb>0 THEN v.pb END AS pb
          FROM daily_valuation v JOIN clock c ON c.prev=v.trade_date
          WHERE v.available_at<=c.date AND cast(v.source_updated_at AS DATE)<=c.date
        ), ranked AS (
          SELECT date,instrument_id,free_float_market_cap,turnover_rate,
          CASE WHEN pe IS NOT NULL THEN (rank() OVER (PARTITION BY date ORDER BY pe) +
            (count(*) OVER (PARTITION BY date,pe)-1)/2.0)/count(pe) OVER (PARTITION BY date) END AS pe_percentile,
          CASE WHEN pb IS NOT NULL THEN (rank() OVER (PARTITION BY date ORDER BY pb) +
            (count(*) OVER (PARTITION BY date,pb)-1)/2.0)/count(pb) OVER (PARTITION BY date) END AS pb_percentile
          FROM valuation
        )
        SELECT e.date,e.instrument_id,v.* EXCLUDE (date,instrument_id),
               p.* EXCLUDE (date,industry_id),f.* EXCLUDE (date,instrument_id,industry_id),
               g.* EXCLUDE (date,industry_id)
        FROM events e JOIN clock c ON c.date=e.date
        LEFT JOIN ranked v ON v.date=e.date AND v.instrument_id=e.instrument_id
        LEFT JOIN financing f ON f.date=e.date AND f.instrument_id=e.instrument_id
        LEFT JOIN sectors s ON s.date=e.date AND s.instrument_id=e.instrument_id
        LEFT JOIN prices p ON p.date=e.date AND p.industry_id=s.industry_id
        LEFT JOIN sectors prev ON prev.date=c.prev AND prev.instrument_id=e.instrument_id
        LEFT JOIN sector_margin g ON g.date=e.date AND g.industry_id=prev.industry_id
        ORDER BY 1,2
    """).df()
    df.date = df.date.astype("datetime64[ns]")
    pd.testing.assert_frame_equal(df[KEYS], keys[KEYS].sort_values(KEYS, ignore_index=True))
    return df.astype({k: "float64" for k in df if k not in KEYS})


def development(daily):
    WORK.mkdir(exist_ok=True, parents=True)
    inputs = read(PRIOR / "inputs.json")["panels"]
    samples = []
    for channel, cols in {"A": HISTORY, "B": BASE["B"]}.items():
        source = PRIOR / f"{channel}.parquet"
        check_boundary(source)
        require(file_hash(source) == inputs[channel], "Frozen input changed")
        frame = pd.read_parquet(source, columns=KEYS + LABELS + list(cols))
        validate(frame)
        samples.append(frame)
    pd.testing.assert_frame_equal(
        samples[0][KEYS + LABELS], samples[1][KEYS + LABELS], check_exact=True
    )
    data = samples[0].merge(samples[1].drop(columns=LABELS), on=KEYS, validate="one_to_one")
    parts = []
    with duckdb.connect(config={"threads": 4}) as db:
        db.execute("SET TimeZone='Asia/Shanghai'")
        for year, events in data.groupby(data.date.dt.year):
            sources(db, daily, year, END)
            part = enrich(db, events[KEYS])
            print(year, part.notna().sum().to_dict(), flush=True)
            parts.append(part)
    data = data.merge(pd.concat(parts), on=KEYS, validate="one_to_one")
    validate(data)
    require(len(data) == 69434, "Development cohort changed")
    audit = {
        "inputs": inputs,
        "panels": {},
        "units": FIELDS,
        "visible": VISIBLE,
        "years": [],
        "cutoff": [START, END],
        "timezone": "Asia/Shanghai",
        "membership": "SW_L1:SW",
    }
    for year, events in data.groupby(data.date.dt.year):
        mature = events[events.tradable & events.target.notna()]
        count = {k: int(mature[k].count()) for cols in FIELDS.values() for k in cols}
        audit["years"].append(
            {
                "year": int(year),
                "first_events": len(events),
                "mature": len(mature),
                "available": count,
                "margin_all": int(mature[list(MARGIN)].notna().all(axis=1).sum()),
            }
        )
    for channel, cols in FIELDS.items():
        path = WORK / f"{channel}.parquet"
        frame = data[KEYS + LABELS + list(cols)].sort_values(KEYS, ignore_index=True)
        if not path.exists():
            frame.to_parquet(path, index=False)
            path.chmod(0o400)
        check_boundary(path)
        stored = pd.read_parquet(path)
        pd.testing.assert_frame_equal(
            frame[KEYS + LABELS], stored[KEYS + LABELS], check_exact=True
        )
        pd.testing.assert_frame_equal(frame, stored, atol=1e-14, rtol=1e-13)
        audit["panels"][channel] = file_hash(path)
    freeze(WORK / "inputs.json", audit)
    (WORK / "inputs.json").chmod(0o400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    development(parser.parse_args().daily)
