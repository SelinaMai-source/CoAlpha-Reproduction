"""In-memory fixtures for full-universe timing, label and replay invariants."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from studies.full_market import panel as p


def test_status_changes_require_known_and_effective_dates():
    d = pd.bdate_range("2020-02-03", periods=7)
    x = pd.DataFrame({"date": d, "instrument_id": "A"})
    status = pd.DataFrame(
        {
            "instrument_id": ["A", "A"],
            "name": ["*ST A", "A"],
            "state_code": [2, 1],
            "effective_from": [d[1], d[5]],
            "known_at": [d[3], d[4]],
        }
    )
    assert p.restricted(x, status).tolist() == [False, False, False, True, True, False, False]
    later = status.copy()
    later.loc[1, "effective_from"] = d[6]
    np.testing.assert_array_equal(p.restricted(x, later)[:5], p.restricted(x, status)[:5])


def test_one_price_limits_only():
    frame = pd.DataFrame(
        {
            "high": [11.0, 9.0, 11.0, 10.0, 11.0],
            "low": [11.0, 9.0, 10.0, 10.0, 11.0],
            "limit_up": [11.0, 11.0, 11.0, 11.0, np.nan],
            "limit_down": 9.0,
        }
    )
    assert p.within_session(frame).tolist() == [True, True, False, False, False]


def fixture_frame(calendar):
    return pd.DataFrame(
        {
            "date": calendar,
            "instrument_id": "A",
            "tradable": True,
            "_entry": np.arange(len(calendar)) + 10.0,
            "_exit": np.arange(len(calendar)) + 10.0,
        }
    )


def test_targets_count_market_days_and_do_not_bridge_absent_marks():
    d = pd.bdate_range("2020-08-03", periods=20)
    frame = fixture_frame(d).drop(index=[2, 6]).reset_index(drop=True)
    frame.loc[frame.date == d[4], "_entry"] = np.nan
    x = p.attach_targets(frame, d).set_index("date")
    assert np.isnan(x.at[d[0], "target_5"])
    assert x.at[d[0], "target_10"] == pytest.approx(21 / 11 - 1)
    assert np.isnan(x.at[d[1], "target_5"])
    assert np.isnan(x.at[d[3], "target_5"])
    assert x.at[d[3], "tradable"]
    assert x.at[d[4], "target_5"] == pytest.approx(20 / 15 - 1)


def test_no_split_or_endpoint_crossing_and_no_forward_mask():
    d = pd.bdate_range("2021-12-01", "2022-01-31")
    split = d.get_loc("2021-12-31")
    x = fixture_frame(d)
    x.loc[0, "tradable"] = False
    baseline = p.attach_targets(x.copy(), d)
    changed = x.copy()
    changed.loc[d > pd.Timestamp(p.SPLIT), ["_entry", "_exit"]] = np.nan
    altered = p.attach_targets(changed, d)
    pd.testing.assert_series_equal(baseline.tradable, altered.tradable)
    pd.testing.assert_frame_equal(baseline.loc[:split], altered.loc[:split])
    for h in [5, 10]:
        col = f"target_{h}"
        assert np.isnan(baseline.at[0, col])
        assert np.isfinite(baseline.at[split - h - 1, col])
        assert baseline.loc[split - h : split, col].isna().all()
        assert baseline[col].iloc[-(h + 1) :].isna().all()
        assert baseline[col].iloc[-(h + 2)] > 0


def test_read_time_bounds_and_projection(monkeypatch):
    seen = {}
    root = p.Path("sample")
    monkeypatch.setattr(p.Path, "glob", lambda self, name: [root])

    def fake(files, **kw):
        seen.update(kw)
        return type(
            "Batch",
            (),
            {
                "to_pandas": lambda self, **kwargs: pd.DataFrame(
                    {"trade_date": [date(2020, 1, 2)]}
                )
            },
        )()

    monkeypatch.setattr(p.pq, "read_table", fake)
    lo, hi = date(2020, 1, 1), date(2020, 1, 31)
    p.part(root, "table", ["instrument_id"], lo, hi, visible=True)
    assert seen["columns"] == ["trade_date", "instrument_id"]
    assert seen["filters"] == [
        ("trade_date", ">=", lo),
        ("trade_date", "<=", hi),
        ("available_at", "<=", hi),
    ]


def test_replay_refuses_missing_or_changed_binding(monkeypatch):
    path = p.Path("unused")
    monkeypatch.setattr(p.Path, "is_file", lambda _: True)
    monkeypatch.setattr(p, "fingerprint", lambda _: "abc")
    with pytest.raises(ValueError):
        p.replay_authorized(None, path)
    for flag, key in [(False, "abc"), (True, "bad")]:
        obj = {"frozen": flag, "development_sha256": key}
        monkeypatch.setattr(p.Path, "read_text", lambda _, obj=obj: json.dumps(obj))
        with pytest.raises(ValueError):
            p.replay_authorized(path, path)
    monkeypatch.setattr(
        p.Path, "read_text", lambda _: json.dumps({"frozen": True, "development_sha256": "abc"})
    )
    p.replay_authorized(path, path)
