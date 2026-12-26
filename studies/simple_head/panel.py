"""Two minimal, disjoint event panels. Only five administrative columns are shared."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from coalpha.micro_panel import KEYS, require
from coalpha.state import file_hash, freeze, read
from studies.intraday_v2.mine import check_boundary
from studies.masked_pro.panel import LABELS, ROOT
from studies.masked_pro.panel import WORK as PRIOR

WORK = ROOT / ".local/simple_head"
START, END = "2018-01-02", "2023-12-29"
FIELDS = {
    "A": {
        "prev_close": "post-adjusted CNY per share at previous close",
        **{
            f"{name}_{n}": meaning
            for name, meaning in {
                "upper": "count of non-paused closes at upper limit",
                "premium": "mean following open / pre-close minus one after prior limit closes, fraction, zero if none",
                "high": "highest post-adjusted high, CNY per share",
                "low": "lowest post-adjusted low, CNY per share",
                "volume": "mean daily volume, shares",
                "amount": "mean daily traded amount, CNY",
            }.items()
            for n in (60, 120)
        },
    },
    "B": {
        "up_min_amount": "CNY traded during rising minutes",
        "down_min_amount": "CNY traded during falling minutes",
        "up_min_volume": "shares traded during rising minutes",
        "down_min_volume": "shares traded during falling minutes",
    },
}
VISIBLE = {
    channel: {
        field: "previous close" if channel == "A" else "session close" for field in fields
    }
    for channel, fields in FIELDS.items()
}
BASE60 = ["prev_close", "upper_60", "high_60", "low_60", "volume_60", "amount_60"]


def history(db, keys):
    """Use T and T-1 for cohort membership. All numeric features end at T-1."""
    db.register("event_keys", keys[KEYS])
    db.execute("""
        CREATE OR REPLACE TEMP TABLE observations AS
        WITH cal AS (
          SELECT trade_date, row_number() OVER (ORDER BY trade_date) AS seq
          FROM (SELECT DISTINCT trade_date FROM trade_calendar WHERE exchange IN ('XSHG','XSHE'))
        )
        SELECT d.trade_date AS date,d.instrument_id,seq,d.paused,d.volume,d.amount,
               d.open/nullif(d.pre_close,0)-1 AS gap,
               abs(d.close-d.limit_up)<=0.005 AND NOT d.paused AS hit,
               a.close_post,a.high_post,a.low_post
        FROM daily_raw d JOIN cal USING(trade_date)
        LEFT JOIN daily_post_adjusted a USING(trade_date,instrument_id)
        SEMI JOIN event_keys USING(instrument_id)
    """)
    terms = []
    for n in (60, 120):
        within = f"h.seq>=t.seq-{n}"
        terms.append(f"""
            count(*) FILTER ({within}) AS n_{n},
            sum(h.hit::INT) FILTER ({within}) AS upper_{n},
            coalesce(avg(h.gap) FILTER (h.prior_hit AND NOT h.paused AND h.seq>t.seq-{n}),0) AS premium_{n},
            max(h.high_post) FILTER ({within}) AS high_{n},
            min(h.low_post) FILTER ({within}) AS low_{n},
            avg(h.volume) FILTER ({within}) AS volume_{n},
            avg(h.amount) FILTER ({within}) AS amount_{n}""")
    data = db.sql(
        """
        WITH eligible AS (
          SELECT e.date,e.instrument_id,e.seq,p.close_post
          FROM observations e JOIN event_keys USING(date,instrument_id)
          JOIN observations p ON p.instrument_id=e.instrument_id AND p.seq=e.seq-1
          WHERE e.hit AND NOT p.hit AND NOT p.paused
        ), lagged AS (
          SELECT *,lag(hit) OVER w AND seq-lag(seq) OVER w=1 AS prior_hit
          FROM observations WINDOW w AS (PARTITION BY instrument_id ORDER BY seq)
        )
        SELECT t.date,t.instrument_id,t.close_post AS prev_close,
               count(distinct h.seq) AS sessions,max(h.date) AS latest,"""
        + ",".join(terms)
        + """
        FROM eligible t JOIN lagged h ON h.instrument_id=t.instrument_id
          AND h.seq BETWEEN t.seq-120 AND t.seq-1
        GROUP BY 1,2,3 ORDER BY 1,2
    """
    ).df()
    require(
        data.sessions.eq(data.n_120).all() and data.latest.lt(data.date).all(),
        "Invalid historical window",
    )
    data.date = data.date.astype("datetime64[ns]")
    for n in (60, 120):
        columns = [c for c in FIELDS["A"] if c.endswith(f"_{n}")]
        if n == 60:
            columns.append("prev_close")
        data.loc[data[f"n_{n}"].ne(n), columns] = np.nan
    return data[KEYS + list(FIELDS["A"])]


def prepare_year(db, daily, keys, year):
    require(2018 <= year <= 2023 and keys.date.dt.year.eq(year).all(), "Development years only")
    for name in ("daily_raw", "daily_post_adjusted", "trade_calendar"):
        files = [
            str(p)
            for y in (year - 1, year)
            for p in sorted((daily / name / f"year={y}").rglob("*.parquet"))
        ]
        db.read_parquet(files, hive_partitioning=False).filter(
            f"trade_date BETWEEN date '{year - 1}-01-01' AND date '{year}-12-31'"
        ).create_view(name, replace=True)
    return history(db, keys)


def validate(data):
    require(
        not data.duplicated(KEYS).any()
        and not data[KEYS].isna().any().any()
        and data.date.between(START, END).all(),
        "Invalid event keys",
    )
    valid = data.tradable & data.matured_on.gt(data.date) & data.matured_on.le(END)
    crossing = data.date.le("2021-12-31") & data.matured_on.gt("2021-12-31")
    require(not ((~valid | crossing) & data.target.notna()).any(), "Immature outcome")


def build(daily):
    WORK.mkdir(parents=True, exist_ok=True)
    inputs = read(PRIOR / "inputs.json")["panels"]
    base = {}
    for channel, cols in {"A": BASE60, "B": list(FIELDS["B"])}.items():
        path = PRIOR / f"{channel}.parquet"
        check_boundary(path)
        require(file_hash(path) == inputs[channel], "Source changed")
        base[channel] = pd.read_parquet(path, columns=KEYS + LABELS + cols)
        validate(base[channel])
    pd.testing.assert_frame_equal(
        base["A"][KEYS + LABELS], base["B"][KEYS + LABELS], check_exact=True
    )
    audit = {"inputs": inputs, "panels": {}, "years": [], "units": FIELDS, "visible": VISIBLE}
    parts = []
    with duckdb.connect(config={"threads": 4}) as db:
        for year in range(2018, 2024):
            keys = base["A"].loc[base["A"].date.dt.year.eq(year), KEYS]
            part = prepare_year(db, daily, keys, year)
            require(len(part) > 0, "Empty year")
            parts.append(part)
            print(year, len(part), flush=True)
    features = pd.concat(parts, ignore_index=True)
    require(len(features) == 69434, "First-event count changed")
    # Cross-check the shared 60-session columns and retain the original rolling arithmetic.
    observed = features[KEYS].merge(base["A"], on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(features[KEYS], observed[KEYS])
    np.testing.assert_allclose(features[BASE60], observed[BASE60], atol=1e-9, rtol=1e-10)
    a = observed.merge(features.drop(columns=BASE60), on=KEYS, validate="one_to_one")
    b = features[KEYS].merge(base["B"], on=KEYS, validate="one_to_one")
    pd.testing.assert_frame_equal(a[KEYS + LABELS], b[KEYS + LABELS], check_exact=True)
    for year, rows in a.groupby(a.date.dt.year):
        audit["years"].append(
            {
                "year": int(year),
                "first_events": len(rows),
                "mature": int(rows.target.notna().sum()),
                "complete_60": int(rows.upper_60.count()),
                "complete_120": int(rows.upper_120.count()),
            }
        )
    for channel, data in {"A": a, "B": b}.items():
        data = data[KEYS + LABELS + list(FIELDS[channel])].sort_values(KEYS, ignore_index=True)
        validate(data)
        path = WORK / f"{channel}.parquet"
        if not path.exists():
            data.to_parquet(path, index=False)
        check_boundary(path)
        # Floating AVG reductions can depend on thread order. Verify those
        # within machine precision, then bind the original bytes in the frozen manifest.
        stored = pd.read_parquet(path)
        means = (
            ["premium_60", "premium_120", "amount_120", "volume_120"] if channel == "A" else []
        )
        pd.testing.assert_frame_equal(
            data.drop(columns=means), stored.drop(columns=means), check_exact=True
        )
        if means:
            np.testing.assert_allclose(data[means], stored[means], atol=1e-15, rtol=1e-14)
        if path.stat().st_mode & 0o222:
            path.chmod(0o400)
        audit["panels"][channel] = file_hash(path)
    freeze(WORK / "inputs.json", audit)
    if (WORK / "inputs.json").stat().st_mode & 0o222:
        (WORK / "inputs.json").chmod(0o400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    build(parser.parse_args().daily)
