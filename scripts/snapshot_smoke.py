"""Exercise the factor and rolling predictor on a small real ZyQuant snapshot slice."""
import argparse
from datetime import date
from pathlib import Path
import time

from coalpha.data import paper_panel
from coalpha.factor import Factor, Sandbox
from coalpha.fitness import metrics
from coalpha.paper import rolling
from coalpha.state import file_hash, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import pandas as pd
    from zyquant import DataSnapshot, __version__

    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    snapshot = DataSnapshot(args.snapshot, verify_hashes=False)
    first, last = date(2018, 12, 3), date(2021, 12, 31)
    seed = snapshot.raw_bars(first, first, cutoff=first, fields=["trade_date", "instrument_id", "paused", "open"])
    universe = sorted(seed.loc[~seed.paused & seed.open.gt(0), "instrument_id"].unique())[:60]
    if len(universe) != 60:
        raise RuntimeError("The real diagnostic cohort is incomplete")
    bars = snapshot.raw_bars(first, last, instruments=universe, cutoff=last,
                             fields=["trade_date", "instrument_id", "open", "high", "low", "close", "volume", "paused"])
    bars = bars.rename(columns={"trade_date": "date"})
    calendar = snapshot.table("trade_calendar", start=first, end=last, cutoff=last, fields=["trade_date"]).trade_date
    days = pd.DatetimeIndex(pd.to_datetime(calendar)).drop_duplicates().sort_values()
    panel = paper_panel(bars, days, 10)
    factor = Factor("def liquidity_impact(df):\n    return (df.high - df.close) / (df.volume + 1e-9)",
                    "Published high-minus-close liquidity impact illustration", ("high", "close", "volume"), 1)
    runner = Sandbox(root)
    runner.probe()
    values, coverage = runner.validate_values(factor, panel.features())
    joined = values.merge(panel.labels, on=["date", "instrument_id"], validate="one_to_one")
    split = {"train": ["2019-01-01", "2020-06-30"], "test": ["2021-01-01", "2021-12-01"]}
    result = {}
    for learner in ("LightGBM", "Ridge"):
        prediction = rolling(joined, days, split, ["value"], estimator=learner)
        valid = prediction.merge(panel.labels, on=["date", "instrument_id"], validate="one_to_one")
        result[learner] = metrics(valid.loc[valid.valid].rename(columns={"score": "value"}), with_mi=False)
    write(args.output, {"status": "COMPLETE", "classification": "PROJECT_EXTENSION",
                        "name": "published formula execution on real ZyQuant OHLCV",
                        "snapshot": args.snapshot.name, "snapshot_manifest_sha256": file_hash(args.snapshot / "manifest.json"),
                        "zyquant_version": __version__, "instrument_count": len(universe), "coverage": coverage,
                        "label_horizon": 10, "split": split, "factor_ast_sha256": factor.ast_hash,
                        "has_llm": False, "has_account": False, "metrics": result,
                        "elapsed_seconds": round(time.monotonic() - started, 2)})


if __name__ == "__main__":
    main()
