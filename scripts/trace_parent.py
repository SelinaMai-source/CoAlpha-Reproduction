"""Separate a fixed signal's cross-sectional ranks from learned model ranks."""

import argparse
from pathlib import Path
from coalpha.archive import reviewed_parent
from coalpha.data import KEYS
from coalpha.factor import Factor, Sandbox
from coalpha.fitness import metrics
from coalpha.paper import get_panel, paper_task, dataset_spec
from coalpha.state import write


def trace(root, archive):
    profile = "deepseek_reproduction"
    panel, _, info = get_panel(root, profile, "CSI300", 10)
    cfg = dataset_spec(root, "CSI300")
    parent = reviewed_parent(root, archive, paper_task(profile, 10), info)
    runner = Sandbox(root)
    runner.probe()
    values = runner.compute(
        Factor.from_dict(parent), panel.features(cfg["test"][1], scoped=True)
    )
    values["value"] *= parent["direction"]
    xy = values.merge(panel.labels, on=KEYS, validate="one_to_one")
    xy = xy.loc[xy.valid]
    past = xy.loc[xy.date.between(*cfg["train"]) & (xy.matured_at < "2020-01-01")]
    test = xy.loc[xy.date.between(*cfg["test"])]
    return {
        "classification": "ARCHIVED_PARENT_DIAGNOSTIC",
        "training_direction": parent["direction"],
        "parent_trial": parent["factor_id"],
        "dataset_sha256": info["bars_sha256"],
        "development": metrics(past, with_mi=False),
        "test": metrics(test, with_mi=False),
        "test_by_signal_year": {
            str(k): metrics(g, with_mi=False) for k, g in test.groupby(test.date.dt.year)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, trace(Path(__file__).resolve().parents[1], args.archive))
