"""Offline parity and failure checks for concurrent instrument workers."""

import pandas as pd
import pytest
from coalpha.factor import Factor
from coalpha.parallel_checks import PanelSandbox
from test_engine import ROOT, sandbox, stock_data


def definition(code="df['close'].diff(2)", window=3):
    return Factor(
        "def probe(df):\n    return " + code,
        "transport fixture",
        ("close",),
        window,
        stock_scope="instrument",
        dependency="finite",
    )


def test_serial_parallel_parity():
    original = sandbox()
    parallel = PanelSandbox(ROOT, workers=3)
    data, dates = stock_data()
    data = data.loc[
        ~((data.instrument_id == "AA") & data.date.isin(dates[[14, 16, 19, 36]]))
    ].copy()
    data["scope_member"] = ~data.date.isin(dates[[1, 6]])
    data = data.sample(frac=1, random_state=2)
    expected, stats = original.validate_values(definition(), data, enforce_window=True)
    actual, parallel_stats = parallel.validate_values(definition(), data, enforce_window=True)
    pd.testing.assert_frame_equal(expected, actual)
    assert parallel_stats == stats


@pytest.mark.parametrize("failure", ["truncated", "perturbed", "window", "none"])
def test_temporal_and_window_failures(tmp_path, failure):
    data, _days = stock_data()
    data["scope_member"] = True
    dut = PanelSandbox(tmp_path)
    records = []

    def run(spec, group, keys, scoped, name):
        assert scoped and name == "probe" and list(group) == keys + ["close", "scope_member"]
        records.append(len(group))
        value = group.close.to_numpy().copy()
        if (
            (failure == "truncated" and 10 < len(group) < len(data))
            or (failure == "perturbed" and group.close.max() > data.close.max())
            or (failure == "window" and len(group) == 6)
        ):
            value[:] += 1
        return group[keys].assign(value=value)

    dut._run_ordered = run
    if failure in ("truncated", "perturbed"):
        with pytest.raises(AssertionError):
            dut.validate_values(definition(), data)
    else:
        _, report = dut.validate_values(definition(), data)
        assert ("window_warning" in report) == (failure == "window")
        assert len(records) == 7
        if failure == "window":
            with pytest.raises(ValueError, match="dependency exceeds"):
                dut.validate_values(definition(), data, enforce_window=True)


def test_parallel_checker_refuses_expensive_callbacks_and_duplicate_keys(tmp_path):
    data, _ = stock_data()
    data["scope_member"] = True
    runner = PanelSandbox(tmp_path)
    with pytest.raises(ValueError, match="callbacks"):
        runner.validate_values(definition("df.close.rolling(2).apply(np.mean)"), data)
    with pytest.raises(ValueError, match="Duplicate"):
        runner.validate_values(definition(), pd.concat([data, data]))


def test_in_place_input_mutation_refused(tmp_path):
    frame, _ = stock_data()
    frame["scope_member"] = True
    runner = PanelSandbox(tmp_path)
    runner._prepare(frame)
    frame.loc[0, "close"] += 1
    with pytest.raises(ValueError, match="changed after"):
        runner._prepare(frame)


def test_export_replay_never_replaces_old_values(tmp_path):
    from coalpha.panel_mining import _export_once
    from coalpha.state import file_hash

    frame, _ = stock_data()
    frame = frame[["date", "instrument_id", "close"]].rename(columns={"close": "value"})
    p = tmp_path / "values" / "sample.parquet"
    h = _export_once(p, frame)
    original = p.stat().st_ino
    assert _export_once(p, frame, h) == h and original == p.stat().st_ino
    frame.loc[0, "value"] += 1
    with pytest.raises(ValueError, match="Recomputed"):
        _export_once(p, frame, h)
    with pytest.raises(ValueError, match="Previous"):
        _export_once(p, frame)
    assert file_hash(p) == h and original == p.stat().st_ino
