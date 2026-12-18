"""Synthetic, segmented clocks for the frozen-direction validation command."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from coalpha.contracts import identity
from coalpha.data import KEYS, paper_panel
from coalpha.factor import Factor
from coalpha.paper import paper_task
from coalpha.snapshot import prefix_identity
from coalpha.state import Blocked, digest, read, write

spec = spec_from_file_location(
    "light_validation", Path(__file__).resolve().parents[1] / "scripts/validate_light_pool.py"
)
light = module_from_spec(spec)
spec.loader.exec_module(light)


class Worker:
    def probe(self):
        return "VERIFIED"

    def compute(self, spec, frame):
        assert frame.date.max() <= light.END
        assert "target" not in frame and "matured_at" not in frame
        return frame[KEYS].assign(value=frame[spec.fields[0]])


@pytest.fixture
def dataset(tmp_path):
    days = (
        pd.DatetimeIndex(["2010-12-31"])
        .append(pd.bdate_range("2019-12-01", "2020-01-31"))
        .append(pd.bdate_range("2020-12-01", "2021-01-31"))
    )
    n = len(days)
    rank = np.tile(np.arange(1.0, 6.0), n)
    date = days.repeat(5)
    delta = np.repeat(np.arange(n), 5) * np.where(date.year == 2020, -1, 1)
    data = pd.DataFrame(
        {
            "date": date,
            "instrument_id": list("abcde") * n,
            "volume": 10.0 - rank,
            "close": rank,
            "open": 1000.0 + delta * rank,
            "high": 20.0,
            "low": 1.0,
            "member": True,
            "paused": False,
        }
    )
    folder = tmp_path / ".local/data/deepseek_reproduction/CSI300"
    folder.mkdir(parents=True)
    data.to_parquet(folder / "bars.parquet", index=False)
    pd.DataFrame({"date": days}).to_parquet(folder / "bars.calendar.parquet", index=False)
    run = tmp_path / ".local/runs/gf_light/live"
    train_days = days[days.year <= 2019]
    train = paper_panel(data.loc[data.date.dt.year <= 2019], train_days, 10)
    task = paper_task("gf_light", 10)
    bound = {
        "task_spec": task.as_dict(),
        "task_hash": task.hash,
        "config": {
            "dataset": "CSI300",
            "enable_llm_review": True,
            "horizon": 10,
            "parent_pool": 6,
        },
        "data": {"prefix": prefix_identity(train.inputs, train_days, "2019-12-31")},
    }
    write(run / "identity.json", bound)
    write(
        run / "run_manifest.json",
        {"run_identity": digest(bound), "profile": "gf_light", "task_hash": task.hash},
    )
    pool = []
    for slot, (field, direction) in enumerate((("volume", -1), ("close", 1))):
        factor = Factor(
            f"def f(df): return df['{field}']",
            "synthetic",
            (field,),
            1,
            stock_scope="instrument",
            dependency="finite",
        )
        trial = ["initial", "mock", slot]
        key = digest(trial)
        row = (
            factor.registered()
            | identity(key, factor.code, task, factor.registered())
            | {
                "factor_id": key,
                "trial": trial,
                "score": {"rank_ic": 1.0},
                "direction": direction,
                "status": "EVALUATED",
                "review_status": "REVIEW_PASSED",
            }
        )
        write(run / "trials" / (key + ".json"), row)
        pool.append(row)
    write(run / "candidate_pool.json", pool)
    write(run / "status.json", {"status": "COMPLETE", "candidates": 2})
    write(run / "generations/initial.json", {"qualified": [r["factor_id"] for r in pool]})
    return tmp_path, folder, run


def test_physical_predicate_pit_fixed_orientation_and_pairs(dataset, monkeypatch):
    root, _, _ = dataset
    scanned = []
    original = pd.read_parquet

    def limited(file, *args, **kwargs):
        assert kwargs["engine"] == "pyarrow" and kwargs["filters"] == [
            ("date", "<=", pd.Timestamp("2020-12-31"))
        ]
        result = original(file, *args, **kwargs)
        assert result.date.max().year <= 2020
        scanned.append(file.name)
        return result

    monkeypatch.setattr(pd, "read_parquet", limited)
    report = light.validate(root, "live", sandbox=Worker(), include_parents=True)
    json.dumps(report, allow_nan=False)
    assert sorted(scanned) == ["bars.calendar.parquet", "bars.parquet"]
    for period, (start, end) in light.PERIODS.items():
        details = report["periods"][period]
        assert details["last_signal"] < end
        assert start <= details["last_maturity"][:10] <= end
    assert report["qualified_initial_diagnostics_only"]["count"] == 0
    pool = report["final_pool"]
    assert pool["direction_agreement"] == 0 and pool["count"] == 2
    for record in [
        *pool["factors"].values(),
        pool["mean_factor_rank_ic"],
        pool["equal_rank_composite"],
    ]:
        assert record["development_rank_ic"] == pytest.approx(1.0)
        assert record["validation_rank_ic"] == pytest.approx(-1.0)
        assert record["fractional_decay"] == pytest.approx(2.0)
        assert record["validation_over_development"] == pytest.approx(-1.0)
    for summary in pool["pairwise"].values():
        assert summary["valid_pairs"] == 1
        assert summary["mean_abs_daily_mean_spearman"] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["empty", "partial", "one"])
def test_no_reselection_or_implicit_parent_promotion(dataset, mode):
    root, _, run = dataset
    count = {"empty": 0, "partial": 1, "one": 1}[mode]
    status = {"empty": "NO_FINAL_ELITE", "partial": "LIVE_REQUEST_LIMIT", "one": "COMPLETE"}[
        mode
    ]
    write(run / "candidate_pool.json", read(run / "candidate_pool.json")[:count])
    write(run / "status.json", {"candidates": count, "status": status})
    report = light.validate(root, "live", sandbox=Worker(), include_parents=True)
    final = report["final_pool"]
    assert final["count"] == int(mode == "one")
    assert report["qualified_initial_diagnostics_only"]["count"] == 2 - final["count"]
    assert final["pairwise"]["development"]["mean_abs_daily_mean_spearman"] is None
    if mode != "one":
        assert final["status"] == "NOT_ESTIMABLE" and final["direction_agreement"] is None
        assert final["mean_factor_rank_ic"]["fractional_decay"] is None


def test_changed_prefix_or_replay_direction_is_refused(dataset):
    root, folder, run = dataset
    path = folder / "bars.parquet"
    bars = pd.read_parquet(path)
    bars.loc[0, "close"] += 1.0
    bars.to_parquet(path, index=False)
    with pytest.raises(Blocked, match="BLOCKED_DATA_IDENTITY"):
        light.validate(root, "live", sandbox=Worker())
    pool = read(run / "candidate_pool.json")
    pool[0]["direction"] *= -1
    write(run / "candidate_pool.json", pool)
    with pytest.raises(ValueError, match="source trial"):
        light.validate(root, "live", sandbox=Worker())


def test_future_dependence_does_not_reach_validation(dataset):
    class Changed(Worker):
        def compute(self, spec, frame):
            result = super().compute(spec, frame)
            result["value"] += len(frame)
            return result

    root, _, _ = dataset
    with pytest.raises(ValueError, match="extension altered"):
        light.validate(root, "live", sandbox=Changed())


def test_zero_ic_has_no_decay():
    result = light._change(0, 0.05)
    assert result["validation_over_development"] is None and result["same_direction"] is None
