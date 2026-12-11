"""Read authorized Hermes historical index metadata with redacted diagnostics."""
import argparse
from pathlib import Path

import requests


def connect(path):
    keys = ("HERMES_CLICKHOUSE_URL", "HERMES_CLICKHOUSE_USER", "HERMES_CLICKHOUSE_PASSWORD")
    conf = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key in keys:
            conf[key] = value.strip().strip("\"'")
    return tuple(conf[key] for key in keys)


def read_query(config, sql, timeout=120):
    url, user, password = config
    try:
        response = requests.post(url, data=sql.encode(), auth=(user, password), timeout=(10, timeout),
                                 allow_redirects=False)
    except requests.RequestException as error:
        raise RuntimeError(f"Hermes connection error: {type(error).__name__}") from None
    if response.status_code != 200:
        raise RuntimeError(f"Hermes query returned HTTP {response.status_code}")
    return response.text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / ".config/hermes.env")
    args = parser.parse_args()
    config = connect(args.config)
    for table, constraint in (("mkt_idxd_csi", "TICKER_SYMBOL IN ('000300','000905')"),
                              ("mkt_idxd_hsi", "TICKER_SYMBOL IN ('HSI','HSCI')"),
                              ("mkt_idxd", "TICKER_SYMBOL IN ('SPX','SP500','GSPC','^GSPC')")):
        sql = f"""SELECT TICKER_SYMBOL, INDEX_ID, EXCHANGE_CD, count(), min(TRADE_DATE), max(TRADE_DATE)
        FROM hermes.{table} WHERE {constraint} AND _is_deleted=0
        GROUP BY TICKER_SYMBOL, INDEX_ID, EXCHANGE_CD ORDER BY count() DESC LIMIT 12 FORMAT TSVWithNames"""
        print(table)
        try:
            print(read_query(config, sql))
        except RuntimeError as error:
            print(error)


if __name__ == "__main__":
    main()
