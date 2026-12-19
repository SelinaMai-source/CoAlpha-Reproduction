"""Synthetic pairwise rank checks, including mismatched finite masks and ties."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import spearmanr
from studies.full_market import correlation as c


def brute(values, edges):
    m = values.shape[0]
    answer = np.full((len(edges) - 1, m, m), np.nan)
    for d in range(len(edges) - 1):
        current = values[:, edges[d] : edges[d + 1]]
        for i, a in enumerate(current):
            for j, b in enumerate(current):
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() >= 30 and np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0:
                    answer[d, i, j] = spearmanr(a[ok], b[ok]).statistic
    return answer


def test_day_by_day_matches_scipy_with_common_mask_reranking():
    edges = np.array([0, 29, 59, 133, 388], dtype=np.int64)
    rng = np.random.default_rng(233)
    x = rng.integers(-4, 5, (10, edges[-1])).astype(float)
    x[2:5, ::5] = np.nan
    x[5, ::4] = np.inf
    x[6, ::3] = -np.inf
    x[7] = 1.0
    x[8] = rng.normal(size=x.shape[1])
    x[9] = np.nan
    truth = brute(x, edges)
    np.testing.assert_allclose(c._numpy_days(x, edges), truth, atol=1e-13)
    np.testing.assert_allclose(c._all_days(x, edges), truth, atol=1e-13)
    assert np.isnan(truth[0]).all()
    assert np.isfinite(truth[1, 0, 1])


def test_common_subset_can_be_constant_or_too_small():
    x = np.ones((4, 50))
    x[0, 30:] = 2
    x[1] = np.arange(50)
    x[1, 30:] = np.nan
    x[2] = np.arange(50)
    x[2, 0] = np.nan
    x[3] = -x[1]
    y = c._all_days(x, np.array([0, 50], dtype=np.int64))[0]
    assert np.isnan(y[0, 1]) and np.isnan(y[1, 2])
    assert y[1, 3] == pytest.approx(-1.0)
    assert y[0, 0] == pytest.approx(1.0)


def fixture():
    days = pd.to_datetime(["2018-03-01", "2018-03-02", "2018-03-05"])
    lengths = [35, 100, 35]
    keys = pd.DataFrame(
        {
            "date": days.repeat(lengths),
            "instrument_id": [f"S{k:03}" for size in lengths for k in range(size)],
        }
    )
    x = keys.groupby("date").cumcount().astype(float)
    y = x.copy()
    y.loc[keys.date == days[1]] *= -1
    mask = np.ones(len(x), dtype=bool)
    mask[-6:] = False
    b = y.copy()
    b[x >= 20] = np.nan
    return {
        "panel": keys.assign(tradable=mask),
        "X": keys.assign(value=x),
        "Y": keys.assign(value=y),
        "missing": keys.assign(value=b),
    }


def fake_reader(frames):
    """Exercise Arrow's typed keys, filters and column projection in memory."""
    original = c._read
    encoded = {}
    for name, df in frames.items():
        output = pa.BufferOutputStream()
        pq.write_table(
            pa.Table.from_pandas(df, preserve_index=False), output, row_group_size=43
        )
        encoded[name] = output.getvalue()
    return lambda path, column: original(pa.BufferReader(encoded[path.stem]), column)


def test_equal_date_weights_and_eligible_coverage(monkeypatch):
    monkeypatch.setattr(c, "_read", fake_reader(fixture()))
    labels = ["Y", "missing", "X"]
    r, n = c.matrix("panel", "raw", labels)
    assert list(r.index) == list(r.columns) == list(n.index) == labels
    assert n.at["Y", "X"] == 2 and n.at["X", "X"] == 2
    assert r.at["Y", "X"] == pytest.approx(0.0)
    assert r.missing.isna().all() and n.missing.eq(0).all()
    pd.testing.assert_frame_equal(r.T, r)
    pd.testing.assert_frame_equal(n.T, n)


def test_reject_mismatched_or_unordered_keys(monkeypatch):
    frames = fixture()
    frames["X"] = frames["X"].iloc[::-1]
    with monkeypatch.context() as mp:
        mp.setattr(c, "_read", fake_reader(frames))
        with pytest.raises(ValueError, match="keys differ"):
            c.matrix("panel", "raw", ["X"])
    frames["panel"] = frames["panel"].iloc[::-1]
    monkeypatch.setattr(c, "_read", fake_reader(frames))
    with pytest.raises(ValueError, match="ordered"):
        c.matrix("panel", "raw", ["X"])


def test_empty_and_invalid_ids():
    assert all(x.empty for x in c.matrix("unused", "unused", []))
    for ids in (["a", "a"], ["../b"], [""]):
        with pytest.raises(ValueError, match="identifiers"):
            c.matrix("unused", "unused", ids)
