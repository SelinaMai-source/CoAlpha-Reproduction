"""Synthetic archives only. Replay has no access to adjusted prices or outcomes."""

import sys
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest
from coalpha import micro_panel as m
from studies.intraday_v2 import evaluate, replay


def _put(folder, frame):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / "rows.parquet", index=False)


def _archive(root, year, *, late=False):
    day = replay.END if year == replay.END.year else date(year, 1, 2)
    days = [day, day]
    if year == replay.END.year:
        # An out-of-range event is in the very same July Parquet as the last session.
        days.append(day + timedelta(days=3))
    keys = pd.DataFrame({"trade_date": days, "instrument_id": ["Z", "A", "X"][:len(days)]})
    daily = keys.assign(
        open=10.0, low=10.0, high=11.0, close=11.0, pre_close=10.0, limit_up=11.0,
        volume=2400, amount=24000.0, paused=False,
    )
    valuation = keys.assign(available_at=day, turnover_rate=0.5)
    valuation.loc[0, "available_at"] = day + timedelta(days=1)
    tables = {
        "daily_raw": daily,
        "daily_valuation": valuation,
        "selection": daily[m.SOURCE_KEYS + ["close", "limit_up"]],
    }
    if year <= m.DEV_END.year:
        tables["trade_calendar"] = pd.DataFrame({"trade_date": [day], "exchange": "XSHE"})
        tables["daily_post_adjusted"] = keys.assign(open_post=11.0, close_post=11.0)
    for name, data in tables.items():
        _put(root / name / f"year={year}" / f"month={day.month:02d}", data)

    bars = []
    for instrument, clock in (("Z", m.CLOCK), ("A", m.EXTENDED)):
        times = pd.Timestamp(day, tz="Asia/Shanghai") + pd.to_timedelta(clock, unit="m")
        frame = pd.DataFrame({
            "trade_date": day, "instrument_id": instrument, "bar_time": times,
            "event_available_at": times, "high": 10.0, "low": 10.0, "close": 10.0,
            "volume": 10, "amount": 100.0,
        })
        frame.loc[1, "high"] = 10.3
        frame.loc[5, "high"] = 11.0
        frame.loc[len(clock) - 1, ["high", "close"]] = 11.0
        if late:
            frame.loc[len(clock) - 1, "event_available_at"] = times[-1] + pd.Timedelta(minutes=2)
        bars.append(frame)
    _put(root / "minute_bars" / f"trade_date={day}", pd.concat(bars))
    if year == replay.END.year:
        # These files must be pruned at partition discovery, before DuckDB opens them.
        for path in ("minute_bars/trade_date=2026-07-27", "daily_raw/year=2026/month=08"):
            folder = root / path
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "invalid.parquet").write_bytes(b"out-of-range partition")


def _lock(monkeypatch, dev, definitions):
    monkeypatch.setattr(evaluate, "PANEL", dev)
    monkeypatch.setattr(evaluate, "frozen_library", lambda: ({}, definitions, {}))


def test_replay_cli_matches_development_and_prunes_later_dates(tmp_path, monkeypatch):
    for year in range(replay.START.year, replay.END.year + 1):
        _archive(tmp_path, year)
    dev, out = tmp_path / "dev.parquet", tmp_path / "replay.parquet"
    reference, _ = m.build(tmp_path, [tmp_path])
    reference.to_parquet(dev, index=False)
    _lock(monkeypatch, dev, ["synthetic"])
    for table in ("trade_calendar", "daily_post_adjusted"):
        (tmp_path / table).rename(tmp_path / f"hidden_{table}")
    monkeypatch.setattr(sys, "argv", [
        "replay", "--daily", str(tmp_path), "--minutes", str(tmp_path),
        "--dev", str(dev), "--output", str(out),
    ])
    replay.main()
    result = pd.read_parquet(out)
    assert list(result) == m.KEYS + m.FEATURES
    assert len(result) == 18 and result.date.max() == pd.Timestamp(replay.END)
    assert result.instrument_id.to_list() == ["A", "Z"] * 9
    assert result.mins_3pct_to_limit.eq(4).all()
    assert result.last30m_amount.tolist() == [3100.0, 3000.0] * 9
    assert result.turnover.isna().tolist() == [False, True] * 9
    pd.testing.assert_frame_equal(
        result.iloc[:len(reference)], reference[replay.COLUMNS], check_exact=True
    )
    with pytest.raises(FileExistsError):
        replay.main()


def test_empty_library_and_drift_stop_before_extension(tmp_path, monkeypatch):
    dev, out = tmp_path / "dev.parquet", tmp_path / "replay.parquet"
    ref = pd.DataFrame({field: [1.0] for field in m.FEATURES}).assign(
        date=pd.Timestamp(replay.START).as_unit("ns"), instrument_id="A"
    )[replay.COLUMNS]
    ref.to_parquet(dev, index=False)
    opened = []

    def fake_year(db, daily, minutes, year):
        opened.append(year)
        assert year <= m.DEV_END.year
        if year == replay.START.year:
            return ref.assign(open=np.nextafter(1.0, 2.0))
        return ref.iloc[:0]

    monkeypatch.setattr(replay, "_year", fake_year)
    _lock(monkeypatch, dev, [])
    with pytest.raises(ValueError, match="No frozen factors"):
        replay.build(tmp_path, [tmp_path], dev, out)
    assert not opened
    _lock(monkeypatch, dev, ["synthetic"])
    with pytest.raises(AssertionError, match="open"):
        replay.build(tmp_path, [tmp_path], dev, out)
    assert opened == list(range(2018, 2024)) and not out.exists()


def test_late_visibility_blocks_minutes(tmp_path):
    _archive(tmp_path, replay.END.year, late=True)
    with duckdb.connect(":memory:") as db:
        with pytest.raises(ValueError, match="Minute availability"):
            replay._year(db, tmp_path, [tmp_path], replay.END.year)
        with pytest.raises(ValueError, match="Year outside replay"):
            replay._year(db, tmp_path, [tmp_path], replay.END.year + 1)
