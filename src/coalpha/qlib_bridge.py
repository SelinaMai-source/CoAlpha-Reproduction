"""Subprocess bridge for the pinned Qlib environment."""
import argparse
from pathlib import Path

import pandas as pd
import qlib
from qlib.data import D


def export(args):
    key = D.instruments(args.universe)
    membership = D.list_instruments(key, start_time=args.start, end_time=args.end, as_list=False)
    if not membership:
        raise ValueError("No historical instruments available")
    fields = ["open", "high", "low", "close", "volume", "factor"]
    has_pause_status = any((Path(args.provider) / "features").glob("*/paused.day.bin"))
    if has_pause_status:
        fields.append("paused")
    prices = D.features(list(membership), ["$" + name for name in fields], args.start, args.end)
    prices.columns = fields
    prices = prices.reset_index().rename(columns={"instrument": "instrument_id", "datetime": "date"})
    prices["member"] = False
    for name, ix in prices.groupby("instrument_id").groups.items():
        dates = prices.loc[ix, "date"]
        member = pd.Series(False, index=ix)
        for first, last in membership[name]:
            member |= dates.between(first, last)
        prices.loc[ix, "member"] = member
    prices["quote_missing"] = prices[["open", "high", "low", "close", "volume"]].isna().any(axis=1)
    if has_pause_status:
        prices["paused"] = prices["paused"].map({0.0: False, 1.0: True}).astype("boolean")
    else:
        prices["paused"] = prices["volume"].le(0).astype("boolean").mask(prices["volume"].isna())
    prices = prices.loc[prices.member | ~prices.quote_missing | prices.paused.eq(True)].copy()
    prices.to_parquet(args.output, index=False)
    calendar = pd.DataFrame({"date": D.calendar(start_time=args.start, end_time=args.end)})
    calendar.to_parquet(args.output.with_suffix(".calendar.parquet"), index=False)


def features(args):
    from qlib.contrib.data.loader import Alpha158DL, Alpha360DL
    loader = (Alpha158DL if args.model == "Alpha158" else Alpha360DL)()
    table = loader.load(D.instruments(args.universe), args.start, args.end)
    if isinstance(table.columns, pd.MultiIndex):
        table = table["feature"]
    table.reset_index().rename(columns={"instrument": "instrument_id", "datetime": "date"}).to_parquet(
        args.output, index=False)


def book(args):
    from qlib.contrib.evaluate import backtest_daily
    from qlib.contrib.strategy import TopkDropoutStrategy

    scores = pd.read_parquet(args.input).rename(columns={"date": "datetime", "instrument_id": "instrument"})
    scores["instrument"] = scores.instrument.str.upper()
    scores = scores.set_index(["datetime", "instrument"])["score"].sort_index()
    strategy = TopkDropoutStrategy(signal=scores, topk=50, n_drop=5)
    returns, _ = backtest_daily(start_time=args.start, end_time=args.end, strategy=strategy, benchmark=args.benchmark,
                                exchange_kwargs={"deal_price": "open", "open_cost": .0005,
                                                 "close_cost": .0015, "min_cost": 5})
    returns.reset_index().to_parquet(args.output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "features", "backtest"))
    parser.add_argument("--provider", required=True)
    parser.add_argument("--region", required=True, choices=("cn", "us"))
    parser.add_argument("--universe")
    parser.add_argument("--model")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark")
    args = parser.parse_args()
    qlib.init(provider_uri=args.provider, region=args.region, kernels=2, expression_cache=None, dataset_cache=None)
    {"export": export, "features": features, "backtest": book}[args.mode](args)


if __name__ == "__main__":
    main()
