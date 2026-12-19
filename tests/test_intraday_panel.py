"""Synthetic daily and minute partitions for the intraday event panel."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from studies.intraday import panel as p


def test_session_clock_price_path_and_endpoints():
    high = np.full((1, 240), 10.0)
    low = np.full((1, 240), 9.5)
    close = np.full((1, 240), 10.0)
    high[0, [80, 119, 239]] = 11.0
    low[0, [60, 122]] = 9.0
    close[0, [119, 239]] = [10.5, 10.98]
    frame = pd.DataFrame({"open": [10.0], "close": [11.0], "limit_up": [11.0]})
    amount = np.arange(1, 241, dtype="float64").reshape(1, -1)
    data = {
        "high": high,
        "low": low,
        "close": close,
        "amount": amount,
        "volume": np.ones((1, 240)),
    }
    r = p._aggregate(frame, data).iloc[0]
    assert r.first30m_amount == sum(range(1, 31))
    assert r.last30m_amount == sum(range(211, 241))
    assert r.am_amount == sum(range(1, 121))
    assert r.pm_amount == sum(range(121, 241))
    assert r.intraday_vwap == amount.mean()
    assert r.am_ret == pytest.approx(0.05)
    assert r.pm_ret == pytest.approx(11 / 10.5 - 1)
    assert r.intraday_min_ret_std == pytest.approx(
        pd.Series(np.r_[10.0, close[0]]).pct_change().std()
    )
    assert r.high_min_frac == r.first_touch_limit_frac == 81 / 240
    assert r.low_min_frac == 61 / 240
    assert r.touch_limit_mins == 3
    assert r.close_at_limit_flag == 1
    high[:] = 10.0
    assert np.isnan(p._aggregate(frame, data).first_touch_limit_frac.iloc[0])


def test_both_auction_endpoints_fold_without_discarding_size():
    a = np.arange(1, 243, dtype="float64").reshape(1, -1)
    g = p._fold_endpoints({"high": a, "low": a, "close": a, "amount": a, "volume": a})
    np.testing.assert_equal(g["amount"][:, [119, 239]], [[241, 483]])
    np.testing.assert_equal(g["close"][:, [119, 239]], [[121, 242]])
    np.testing.assert_equal(g["low"][:, [119, 239]], [[120, 241]])
    np.testing.assert_equal(g["high"][:, [119, 239]], [[121, 242]])
    assert g["volume"].sum() == a.sum()


def test_unavailable_price_pause_and_split_are_never_labels():
    day = pd.to_datetime(["2021-12-29"] * 7 + ["2021-12-30", "2023-12-30"])
    f = pd.DataFrame(
        {
            "trade_date": day,
            "d1": day + timedelta(days=1),
            "d2": day + timedelta(days=2),
            "paused": False,
            "entry_paused": False,
            "exit_paused": False,
            "entry_open": 10.0,
            "entry_limit": 11.0,
            "entry_post": 20.0,
            "exit_post": 21.0,
        }
    )
    for i, c in enumerate(["paused", "entry_paused", "exit_paused"], start=1):
        f.loc[i, c] = True
    f.loc[4, "entry_open"] = 11.0
    f.loc[5, "entry_post"] = np.nan
    f.loc[6, "exit_post"] = 0.0
    ok, targets = p._targets(f, p.DEV_END)
    assert ok.to_list() == [True, *([False] * 8)]
    assert targets[0] == pytest.approx(0.05)
    assert targets.iloc[1:].isna().all()


def _write(folder, frame):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "part.parquet"
    frame.to_parquet(path, index=False)
    return path


def _archive(root):
    days = [date(2021, 12, 27) + timedelta(days=i) for i in range(5)]
    f = pd.DataFrame(
        {
            "trade_date": days,
            "instrument_id": "X",
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": [11.0, 11.0, 10.0, 10.0, 11.0],
            "volume": 240,
            "amount": 2400.0,
            "limit_up": 11.0,
            "paused": False,
        }
    )

    def daily(name, table):
        return _write(root / name / "year=2021", table)

    daily("daily_raw", f)
    daily("trade_calendar", pd.DataFrame({"trade_date": days, "exchange": "XSHG"}))
    daily(
        "daily_valuation",
        f[p.KEY].assign(turnover_rate=0.2, available_at=[days[0], *days[2:], days[-1]]),
    )
    daily("daily_post_adjusted", f[p.KEY].assign(open_post=[18.0, 20.0, 21.0, 22.0, 23.0]))
    daily("selection", f[[*p.KEY, "close", "limit_up"]].iloc[:2])
    for day in days[:2]:
        utc = pd.Timestamp(day, tz="UTC") + pd.to_timedelta(p.MINUTES - 480, unit="min")
        bars = pd.DataFrame(
            {
                "trade_date": day,
                "instrument_id": "X",
                "bar_time": utc,
                "event_available_at": pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=7),
                "close": 10.0,
                "low": 9.0,
                "high": 11.0,
                "volume": 1,
                "amount": 10.0,
            }
        )
        path = _write(root / "minute_bars" / f"trade_date={day}", bars)
    return path


def test_disk_gate_and_replay_without_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(p, "START", date(2021, 1, 1))
    monkeypatch.setattr(p, "DEV_END", date(2021, 12, 31))
    monkeypatch.setattr(p, "REPLAY_END", date(2021, 12, 31))
    _archive(tmp_path)
    for source in [
        "selection",
        "trade_calendar",
        "daily_raw",
        "daily_valuation",
        "daily_post_adjusted",
        "minute_bars",
    ]:
        # A later partition is unreadable on purpose.
        folder = (
            tmp_path
            / source
            / ("trade_date=2022-01-03" if source == "minute_bars" else "year=2022")
        )
        folder.mkdir()
        (folder / "part.parquet").write_bytes(b"unreleased")
    path = tmp_path / "observations.parquet"
    summary = p.build(tmp_path, [tmp_path], path)
    assert summary["years"][0]["without_minute_archive"] == 1
    assert summary["years"][0]["daily_eligible_closes"] == 3
    assert path.stat().st_mode & 0o777 == 0o600
    assert summary == p.build(tmp_path, [tmp_path], path, verify=True)
    x = pd.read_parquet(path)
    assert len(p.FEATURES) == 20 and x.shape == (2, 24)
    assert x.date.dtype == np.dtype("datetime64[ns]") and x.tradable.dtype == bool
    assert x.tradable.all()
    assert x.turnover.iloc[0] == 0.2 and np.isnan(x.turnover.iloc[1])
    np.testing.assert_allclose(x.target, [21 / 20 - 1, 22 / 21 - 1])
    for source in ["trade_calendar", "daily_post_adjusted"]:
        (tmp_path / source / "year=2021" / "part.parquet").unlink()
    out = tmp_path / "features.parquet"
    p.build(tmp_path, [tmp_path], out, replay=True)
    pd.testing.assert_frame_equal(pd.read_parquet(out), x.iloc[:, :22], check_exact=True)


@pytest.mark.parametrize("broken", ["late", "short", "duplicate"])
def test_reject_unreleased_or_incomplete_minutes(tmp_path, monkeypatch, broken):
    monkeypatch.setattr(p, "START", date(2021, 1, 1))
    monkeypatch.setattr(p, "DEV_END", date(2021, 12, 31))
    path = _archive(tmp_path)
    data = pd.read_parquet(path)
    if broken == "late":
        data.loc[1, "event_available_at"] += pd.Timedelta(milliseconds=1)
    elif broken == "short":
        data = data.iloc[:-1]
    else:
        data.loc[1, "bar_time"] = data.loc[0, "bar_time"]
    data.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="availability|Incomplete|intraday clock"):
        p.build(tmp_path, [tmp_path], tmp_path / "out.parquet")
