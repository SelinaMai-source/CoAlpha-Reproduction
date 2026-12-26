"""Causal construction, unit and cohort checks on synthetic exchange dates."""

import duckdb
import pandas as pd
import pytest
from studies.simple_head.panel import FIELDS, VISIBLE, history, prepare_year, validate


def test_narrow_physical_fields_and_clocks():
    expected = {"prev_close"} | {
        f"{name}_{n}"
        for name in ("upper", "premium", "high", "low", "volume", "amount")
        for n in (60, 120)
    }
    assert set(FIELDS["A"]) == expected
    assert set(FIELDS["B"]) == {
        f"{direction}_min_{kind}"
        for direction in ("up", "down")
        for kind in ("amount", "volume")
    }
    assert set(VISIBLE["A"].values()) == {"previous close"}
    assert set(VISIBLE["B"].values()) == {"session close"}
    for name, unit in FIELDS["B"].items():
        assert ("shares" if name.endswith("volume") else "CNY") in unit


def test_history_membership_lags_windows_and_future_invariance():
    dates = pd.bdate_range("2019-01-01", periods=124)
    daily = pd.DataFrame(
        {
            "trade_date": dates,
            "instrument_id": "x",
            "close": 10.0,
            "pre_close": 10.0,
            "open": 10.0,
            "paused": False,
            "limit_up": 11.0,
            "volume": 100.0,
            "amount": 1000.0,
        }
    )
    # Day 58 has no complete lookback. Day 61 follows a pause. Day 121 follows another hit.
    daily.loc[[0, 58, 61, 90, 120, 121], "close"] = 11.0
    daily.loc[60, "paused"] = True
    daily.loc[1, "open"] = 11.0
    daily.loc[59, "open"] = 10.0
    daily.loc[62, "open"] = 10.1
    daily.loc[91, "open"] = 10.2
    adjusted = daily[["trade_date", "instrument_id"]].assign(
        close_post=20.0, high_post=21.0, low_post=19.0
    )
    adjusted.loc[0, "high_post"] = 30.0
    adjusted.loc[119, "close_post"] = 20.5
    keys = pd.DataFrame({"date": dates[[58, 61, 120, 121]], "instrument_id": "x"})
    with duckdb.connect() as db:
        db.register("trade_calendar", daily[["trade_date"]].assign(exchange="XSHE"))
        db.register("daily_raw", daily)
        db.register("daily_post_adjusted", adjusted)
        result = history(db, keys)
        assert result.date.tolist() == [dates[58], dates[120]]
        assert result.loc[0, list(FIELDS["A"])].isna().all()
        row = result.iloc[1]
        assert row.prev_close == 20.5
        assert row.high_60 == 21 and row.high_120 == 30
        assert row.upper_60 == 2 and row.upper_120 == 4
        assert row.premium_60 == pytest.approx(0.015)
        assert row.premium_120 == pytest.approx(0.0325)
        daily.loc[120:, ["open", "amount", "volume"]] = 1e5
        adjusted.loc[120:, ["close_post", "high_post", "low_post"]] = 1e7
        db.register("daily_raw", daily)
        db.register("daily_post_adjusted", adjusted)
        pd.testing.assert_frame_equal(history(db, keys), result, check_exact=True)
        # If T-1 is missing, no earlier non-limit row may silently replace it.
        db.register("daily_raw", daily.drop(index=119))
        assert history(db, keys).date.tolist() == [dates[58]]


def test_label_maturity_and_development_boundary(tmp_path):
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-12-31"]),
            "instrument_id": "x",
            "tradable": True,
            "target": 0.01,
            "matured_on": pd.to_datetime(["2022-01-04"]),
        }
    )
    with pytest.raises(ValueError, match="Immature"):
        validate(data)
    validate(data.assign(target=float("nan"), tradable=False))
    with pytest.raises(ValueError, match="Development years"):
        prepare_year(None, tmp_path, data, 2024)
