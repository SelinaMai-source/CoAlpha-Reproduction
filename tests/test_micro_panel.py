"""Synthetic checks for minute event clocks, adjusted labels and split boundaries."""

from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest
from coalpha import micro_panel as m


def market():
    frame = pd.DataFrame({"open": [10.0], "limit_up": [11.0], "pre_close": [10.0]})
    grid = {name: np.full((1, 240), 10.0) for name in ("high", "low", "close")}
    grid["amount"] = np.arange(1.0, 241).reshape(1, 240)
    grid["volume"] = grid["amount"] * 2
    return frame, grid


def test_touch_seal_lunch_and_movement_clocks():
    frame, g = market()
    g["high"][0, 119] = 10.3
    g["high"][0, [120, 125, 239]] = 11
    g["low"][0, [120, 121]] = 9, 9.5
    g["close"][0, [125, 239]] = 11
    rec = m.aggregate(frame, g).iloc[0]
    assert rec.first_touch_limit_frac == 121 / 240 and rec.touch_limit_mins == 3
    assert rec.mins_3pct_to_limit == 1
    assert rec.non_limit_mins_after_first == 117
    assert rec.min_after_first_limit_low == 9.5
    assert rec.after_first_limit_amount == sum(range(122, 241))
    assert rec.pre_limit_10m_amount == sum(range(111, 121))
    assert rec.seal_first30m_vol == 2 * sum(range(127, 157))
    assert rec.seal_last30m_vol == 2 * sum(range(211, 241))
    assert rec.up_min_amount == 126 + 240
    assert rec.down_min_amount == 127
    assert rec.intraday_vwap == 0.5
    assert rec.first30m_amount == sum(range(1, 31))
    assert rec.last30m_amount == sum(range(211, 241))


def test_absent_or_boundary_touch_never_wraps_to_previous_day():
    frame, g = market()
    empty = m.aggregate(frame, g).iloc[0]
    assert empty.touch_limit_mins == 0
    assert np.isnan(empty.mins_3pct_to_limit) and np.isnan(empty.after_first_limit_amount)
    assert np.isnan(empty.first_touch_limit_frac) and np.isnan(empty.seal_first30m_vol)
    g["high"][0, -1] = g["close"][0, -1] = 11
    end = m.aggregate(frame, g).iloc[0]
    assert np.isnan(end.min_after_first_limit_low)
    assert (
        end.seal_first30m_vol
        == end.after_first_limit_amount
        == end.non_limit_mins_after_first
        == 0
    )
    assert end.first_touch_limit_frac == 1 and end.mins_3pct_to_limit == 0
    g["high"][0, 0] = 11
    first = m.aggregate(frame, g).iloc[0]
    assert first.pre_limit_10m_amount == 0 and first.after_first_limit_amount == sum(
        range(2, 241)
    )
    assert first.up_min_amount == 240 and first.down_min_amount == 0


def test_feature_only_contract_and_isolation_from_outcomes():
    schema = m.schema()
    assert list(schema["fields"]) == m.FEATURES and len(m.FEATURES) == 21
    assert not set(m.FEATURES).intersection(
        ["target", "tradable", "matured_on", "entry_post", "exit_post"]
    )
    frame, g = market()
    perturbed = frame.assign(target=1e6, tradable=False, entry_post=1000, exit_post=-1)
    pd.testing.assert_frame_equal(
        m.aggregate(perturbed, g), m.aggregate(frame, g), check_exact=True
    )
    g["close"][0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid minute close"):
        m.aggregate(frame, g)


def test_net_return_uses_adjusted_exit_close_and_rejects_only_locked_open():
    frame = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-12-29"] * 7 + ["2021-12-30", "2023-12-29"]),
            "d1": pd.Timestamp("2021-12-30"),
            "d2": pd.Timestamp("2021-12-31"),
            "volume": 1,
            "entry_volume": 1,
            "exit_volume": 1,
            "paused": False,
            "entry_paused": False,
            "exit_paused": False,
            "entry_limit": 11.0,
            "entry_open": 11.0,
            "entry_low": 10.0,
            "entry_high": 11.0,
            "entry_close": 11.0,
            "entry_post": 44.0,
            "exit_post": 40.0,
        }
    )
    frame.loc[1, "entry_low"] = 11.0
    frame.loc[2, "entry_paused"] = True
    frame.loc[3, "exit_paused"] = True
    frame.loc[4, "entry_volume"] = 0
    frame.loc[5, "exit_post"] = np.nan
    frame.loc[6, "paused"] = True
    frame.loc[7, ["d1", "d2"]] = [pd.Timestamp("2021-12-31"), pd.Timestamp("2022-01-04")]
    frame.loc[8, ["d1", "d2"]] = pd.NaT
    live, net, dates = m.targets(frame)
    assert live.tolist() == [True] + [False] * 8
    assert net[0] == pytest.approx(40 * 0.9995 / (44 * 1.0005) - 1)
    assert net.iloc[1:].isna().all()
    assert dates.iloc[7:].isna().all()
    assert dates.iloc[0] == pd.Timestamp("2021-12-31")


def put(folder, df):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_parquet(folder / "part.parquet", index=False)


def test_source_uses_date_predicate_and_never_opens_next_split(tmp_path):
    rows = pd.DataFrame({"trade_date": [date(2021, 12, 31), date(2022, 1, 4)]})
    put(tmp_path / "daily_raw/year=2021", rows)
    poison = tmp_path / "daily_raw/year=2022"
    poison.mkdir()
    (poison / "invalid.parquet").write_bytes(b"invalid")
    with duckdb.connect(":memory:") as con:
        m._source(con, [tmp_path], "daily_raw", 2021, carry=True)
        assert con.sql("SELECT trade_date FROM daily_raw").fetchall() == [(date(2021, 12, 31),)]
        with pytest.raises(ValueError, match="Development years only"):
            m._source(con, [tmp_path], "daily_raw", m.DEV_END.year + 1)


def test_calendar_with_missing_entry_does_not_shift_to_later_quote(tmp_path):
    dates = [date(2023, 1, 6), date(2023, 1, 9), date(2023, 1, 10), date(2023, 1, 11)]
    keys = pd.DataFrame({"trade_date": dates, "instrument_id": "sample"})
    daily = keys.assign(
        open=11.0,
        close=11.0,
        high=11.0,
        low=10.0,
        limit_up=11.0,
        pre_close=10.0,
        volume=1,
        amount=11.0,
        paused=False,
    )
    tables = {
        "selection": daily[m.SOURCE_KEYS + ["close", "limit_up"]].iloc[[0]],
        "daily_raw": daily.drop(1),
        "daily_post_adjusted": keys.assign(open_post=22.0, close_post=23.0),
        "trade_calendar": keys[["trade_date"]].assign(exchange="XSHG"),
        "daily_valuation": keys.assign(available_at=dates[1], turnover_rate=0.2),
    }
    for table, df in tables.items():
        put(tmp_path / table / "year=2023", df)
    with duckdb.connect(":memory:") as con:
        frame = m._events(con, tmp_path, [tmp_path], 2023)
    assert frame.d1.iloc[0] == pd.Timestamp(dates[1])
    assert frame.d2.iloc[0] == pd.Timestamp(dates[2])
    assert frame.turnover.isna().all()
    ok, net, _ = m.targets(frame)
    assert not ok.any() and net.isna().all()


def test_fold_endpoints_and_reject_late_visibility(tmp_path):
    d = date(2023, 1, 6)
    ts = pd.Timestamp(d, tz="Asia/Shanghai") + pd.to_timedelta(m.EXTENDED, unit="m")
    bars = pd.DataFrame(
        {
            "trade_date": d,
            "instrument_id": "asset",
            "bar_time": ts,
            "event_available_at": ts,
            "high": 11.0,
            "low": 10.0,
            "close": 10.5,
            "volume": 1,
            "amount": 10.5,
        }
    )
    frame, _ = market()
    frame = frame.assign(trade_date=pd.Timestamp(d), instrument_id="asset")
    folder = tmp_path / "minute_bars/trade_date=2023-01-06"
    put(folder, bars)
    with duckdb.connect(":memory:") as con:
        rec, n = m._minutes(con, [tmp_path], frame, 2023)
        assert n == 1 and rec["_vol"].iloc[0] == 242
        assert rec.seal_last30m_vol.iloc[0] == 31
        bars.loc[241, "event_available_at"] += pd.Timedelta(seconds=1)
        put(folder, bars)
        with pytest.raises(ValueError, match="Minute availability"):
            m._minutes(con, [tmp_path], frame, 2023)
