"""Independent replay checks without proprietary inputs or external services."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from studies.review_6d.__main__ import (
    COLUMNS,
    check_inputs,
    independent_metrics,
    reconstruct,
    reference_inputs,
)


def test_amplifier_has_intercept_and_no_volatility_threshold():
    df = pd.DataFrame(
        [[2, 1, 0.1, 0.02, 0.04], [0, 1, 0.1, 0.02, 0.04], [np.nan] * 5], columns=COLUMNS
    )
    actual, documented = reconstruct(df)
    assert actual[0] == pytest.approx((2 * (1 + 0.02 / 1.04) - 1) / 1.1)
    assert (actual - documented)[0] == pytest.approx(2 / 1.1)
    assert actual[1] == documented[1] == -1 / 1.1
    assert actual.isna().tolist() == [False, False, True]
    assert (-actual)[0] < (-actual)[1]
    with pytest.raises(ValueError, match="Invalid rate"):
        reconstruct(df.assign(turnover_20=-1))


def test_rank_metric_ties_and_daily_weights():
    df = pd.DataFrame(
        {
            "date": [1] * 3 + [2] * 6,
            "instrument_id": list("abcabcdef"),
            "target": [2, 2, 1, 5, 4, 3, 2, 1, 10],
            "value": [1, 2, 1, 5, 4, 3, 2, 1, 0],
        }
    )
    result = independent_metrics(df.sample(frac=1, random_state=0))
    assert result["head_pairs"] == 2 + 10
    assert result["head_days"] == 2
    assert result["head_pair_accuracy"] == (0.75 + 1) / 2
    assert result["top2_net_return"] == (2 + 4.5) / 2


def test_reference_excludes_current_future_paused_and_late_updates():
    dates = pd.date_range("2020-01-01", periods=62)
    daily = pd.DataFrame(
        {
            "trade_date": dates,
            "instrument_id": "x",
            "close": 10.0,
            "pre_close": 10.0,
            "paused": False,
            "limit_up": 11.0,
            "limit_down": 9.0,
        }
    )
    daily.loc[[0, 1, 60, 61], "close"] = 11.0
    daily.loc[1, "paused"] = True
    val = daily[["trade_date", "instrument_id"]].assign(available_at=dates, turnover_rate=0.1)
    val.loc[59, "turnover_rate"] = 99
    val.loc[59, "available_at"] = dates[60]
    cal = val[["trade_date"]].assign(exchange="XSHE")
    events = pd.DataFrame({"date": dates[59:61], "instrument_id": "x"})
    with duckdb.connect() as db:
        db.register("trade_calendar", cal)
        db.register("daily_valuation", val)
        db.register("daily_raw", daily)
        a = reference_inputs(db, events)
        assert a.loc[0, COLUMNS].isna().all()
        assert a.loc[1, "upper_60"] == 1
        assert a.loc[1, "turnover_20"] == pytest.approx(0.1)
        daily.loc[60:, "close"] = 9.0
        db.register("daily_raw", daily)
        pd.testing.assert_frame_equal(a, reference_inputs(db, events))


def test_out_of_period_event_fails_before_source_read(tmp_path):
    with pytest.raises(ValueError, match="Outside"):
        check_inputs(tmp_path, pd.DataFrame({"date": [pd.Timestamp("2024-01-01")]}))
