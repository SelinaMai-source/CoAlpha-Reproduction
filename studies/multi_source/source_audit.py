"""Offline data inventory. Quarantined disclosures are never merged with mining inputs."""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from coalpha.micro_panel import require
from coalpha.state import file_hash, freeze, read

from .panel import END, KEYS, ROOT, START, WORK


def collect_disclosures(info):
    """Fetch bounded audit records with a caller-supplied authenticated InfoData object."""
    directory = WORK / "provider_probe"
    directory.mkdir(parents=True, exist_ok=True)
    population = pd.read_parquet(WORK / "A.parquet", columns=KEYS)
    require(population.date.between(START, END).all(), "Unbounded population")
    for year, events in population.groupby(population.date.dt.year):
        target = directory / f"observations_{year}.parquet"
        if target.exists():
            continue
        codes = sorted(
            {s.replace(".XSHG", ".SH").replace(".XSHE", ".SZ") for s in events.instrument_id}
        )
        batches = []
        for i in range(0, len(codes), 500):
            batch = codes[i : i + 500]
            rows = info.get_long_hu_bang(
                batch,
                local_path=str(directory) + "/",
                is_local=True,
                begin_date=year * 10000 + 101,
                end_date=min(20231229, year * 10000 + 1231),
            )
            require(
                isinstance(rows, pd.DataFrame) and not rows.empty,
                "Disclosure request unavailable",
            )
            dates = pd.to_datetime(rows.TRADE_DATE.astype(str), format="%Y%m%d")
            require(
                dates.dt.year.eq(year).all()
                and dates.between(START, END).all()
                and rows.MARKET_CODE.isin(batch).all(),
                "Provider crossed date or instrument bounds",
            )
            batches.append(rows.drop(columns=["SECURITY_NAME"]))
        pd.concat(batches, ignore_index=True).to_parquet(target, index=False)
        target.chmod(0o400)


def seat_inventory():
    """A trading date without release/version evidence does not confer availability."""
    events = pd.read_parquet(WORK / "A.parquet", columns=KEYS)
    rows = []
    for y in range(2018, 2024):
        path = WORK / "provider_probe" / f"observations_{y}.parquet"
        raw = pd.read_parquet(path)
        require(
            set(raw)
            == {
                "MARKET_CODE",
                "TRADE_DATE",
                "REASON_TYPE",
                "REASON_TYPE_NAME",
                "CHANGE_RANGE",
                "TRADER_NAME",
                "BUY_AMOUNT",
                "SELL_AMOUNT",
                "FLOW_MARK",
                "TOTAL_AMOUNT",
                "TOTAL_VOLUME",
            },
            "Re-audit any provider schema changes",
        )
        days = pd.to_datetime(raw.TRADE_DATE.astype(str), format="%Y%m%d")
        require(
            days.dt.year.eq(y).all() and days.between(START, END).all(),
            "Unexpected disclosure dates",
        )
        ids = raw.MARKET_CODE.str.replace(".SH", ".XSHG", regex=False).str.replace(
            ".SZ", ".XSHE", regex=False
        )
        observed = pd.DataFrame({"date": days, "instrument_id": ids}).drop_duplicates()
        match = events.merge(observed, on=KEYS, validate="one_to_one")
        rows.append(
            {
                "year": y,
                "rows": len(raw),
                "distinct_instruments": int(ids.nunique()),
                "distinct_disclosures_by_date_and_stock": len(observed),
                "event_key_matches": len(match),
                "missing_buy": int(raw.BUY_AMOUNT.isna().sum()),
                "missing_sell": int(raw.SELL_AMOUNT.isna().sum()),
                "sha256": file_hash(path),
            }
        )
    return {
        "provider": "AmazingData InfoData.get_long_hu_bang",
        "status": "DATA_UNAVAILABLE",
        "reason": "Trading date only. No verifiable release, revision timestamp or explicit seat rank.",
        "unmatched_keys": "unknown, never treated as non-listed",
        "features_exposed": 0,
        "annual": rows,
    }


def official(exchange_dir, day, exchange):
    """Information already published by each market, without reconstructing omitted fields."""
    if exchange == "XSHG":
        data = read(exchange_dir / f"XSHG_{day}.json")
        require(str(data["detailsDate"]) == day.replace("-", ""), "Unexpected exchange date")
        rows = pd.DataFrame(data["result"])
        require(rows.opDate.astype(str).eq(day.replace("-", "")).all(), "Mixed session")
        observed = rows[["stockCode", "rzmre", "rzye", "rqyl", "rzche"]].copy()
    else:
        from openpyxl import load_workbook

        book = load_workbook(exchange_dir / f"XSHE_{day}.xlsx", read_only=True, data_only=True)
        try:
            sheet = book.active
            sheet.reset_dimensions()
            it = sheet.iter_rows(values_only=True)
            header = list(next(it))
            rows = pd.DataFrame(list(it), columns=header)
            observed = rows[
                ["证券代码", "融资买入额(元)", "融资余额(元)", "融券余量(股/份)"]
            ].copy()
        finally:
            book.close()
    observed.columns = [
        "instrument_id",
        "financing_buy_value",
        "financing_balance",
        "securities_lending_balance_volume",
        "financing_repayment_value",
    ][: len(observed.columns)]
    observed.instrument_id = observed.instrument_id.astype(str).str.zfill(6) + "." + exchange
    for k in observed.columns[1:]:
        observed[k] = pd.to_numeric(
            observed[k].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )
    return observed


def margin_checks(daily, exchange_dir):
    # Fixed mid-January and mid-October snapshots, independently of signal outcomes.
    result = []
    with duckdb.connect(config={"threads": 2}) as db:
        for y in range(2018, 2024):
            files = [
                str(p)
                for p in sorted((daily / "daily_margin" / f"year={y}").rglob("*.parquet"))
            ]
            db.read_parquet(files, hive_partitioning=False).create_view("m", replace=True)
            for month in (1, 10):
                day = (
                    db.sql(
                        f"SELECT min(trade_date) FROM m WHERE trade_date>=date '{y}-{month:02}-15'"
                    )
                    .fetchone()[0]
                    .isoformat()
                )
                local = db.sql(
                    "SELECT instrument_id, financing_buy_value,financing_repayment_value,financing_balance,securities_lending_balance_volume FROM m WHERE trade_date=?",
                    params=[day],
                ).df()
                for exchange in ("XSHG", "XSHE"):
                    public = official(exchange_dir, day, exchange)
                    paired = local.merge(
                        public,
                        on="instrument_id",
                        validate="one_to_one",
                        suffixes=("", "_public"),
                    )
                    checks = {}
                    for k in public.columns[1:]:
                        difference = (paired[k] - paired[k + "_public"]).abs().dropna()
                        checks[k] = {
                            "compared": len(difference),
                            "above_one_unit": int(difference.gt(1).sum()),
                        }
                    result.append(
                        {
                            "date": day,
                            "exchange": exchange,
                            "matched": len(paired),
                            "checks": checks,
                        }
                    )
    return result


def clock_checks(daily):
    rows = []
    with duckdb.connect(config={"threads": 2}) as db:
        db.execute("SET TimeZone='Asia/Shanghai'")
        for year in range(2018, 2024):
            record = {"year": year}
            for name in ("daily_valuation", "daily_margin"):
                files = [
                    str(p) for p in sorted((daily / name / f"year={year}").rglob("*.parquet"))
                ]
                db.read_parquet(files, hive_partitioning=False).create_view("d", replace=True)
                n, available, late = db.sql("""
                  SELECT count(*),count(*) FILTER (
                    available_at<=trade_date AND cast(source_updated_at AS DATE)<=trade_date),
                    count(*) FILTER (cast(source_updated_at AS DATE)>trade_date+30)
                  FROM d WHERE trade_date BETWEEN date '2018-01-02' AND date '2023-12-29'
                """).fetchone()
                record[name] = {
                    "rows": n,
                    "visible_same_date": available,
                    "updated_over_30_days_later": late,
                }
            rows.append(record)
    return rows


def audit(daily, exchange_dir):
    manifest = read(WORK / "inputs.json")
    for ch, h in manifest["panels"].items():
        require(file_hash(WORK / f"{ch}.parquet") == h, "Changed panel")
    receipt = {
        "inputs": manifest,
        "seats": seat_inventory(),
        "clocks": clock_checks(daily),
        "exchange_checks": margin_checks(daily, exchange_dir),
    }
    freeze(ROOT / "studies/multi_source/evidence/source_coverage.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--exchange", type=Path, required=True)
    args = parser.parse_args()
    audit(args.daily, args.exchange)
