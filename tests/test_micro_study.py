import pandas as pd
import pytest

from studies.intraday_v2 import evaluate as ev, mine
from coalpha.micro_panel import FEATURES


def test_contract():
    assert set(FEATURES) == set(mine.UNITS)
    assert len({k for k, _ in mine.AGENTS}) == 7
    assert mine.PLAN["enforce_expected_sign"] and mine.PLAN["enable_llm_review"]
    assert mine.PLAN["max_transport_attempts"] == 300


def test_reject_mixed_parquet_before_load(tmp_path, monkeypatch):
    path = tmp_path / "panel.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2024-01-02"])}).to_parquet(
        path, row_group_size=1
    )
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("read before checking"))
    with pytest.raises(ValueError, match="cutoff"):
        ev.inputs(path, development=True)


def test_training_must_mature_in_split(tmp_path):
    path = tmp_path / "panel.parquet"
    frame = pd.DataFrame({k: [1.0] for k in mine.UNITS})
    frame = frame.assign(date=pd.Timestamp("2021-12-31"), instrument_id="a", target=0.5,
                         tradable=True, matured_on=pd.Timestamp("2022-01-05"))
    frame.to_parquet(path)
    with pytest.raises(ValueError, match="Immature"):
        ev.inputs(path, development=True)


def test_reject_flipped_direction_and_tied_accuracy():
    bad = {"expected_sign": 1, "train": {"original": {"rank_ic": -0.02}, "direction": -1}}
    assert ev.sign_gate(bad) == "SIGN_CONTRADICTION"
    for x in (None, 0, float("nan"), 0.5):
        assert not ev.pair_gate({"score": {"head_pair_accuracy": x}})
    assert ev.pair_gate({"score": {"head_pair_accuracy": 0.5001}})


def test_prefix_proof_detects_future_read(monkeypatch):
    data = pd.DataFrame({k: [1., 2., 3.] for k in mine.UNITS})
    data["date"] = pd.to_datetime(["2019-01-02", "2020-03-11", "2022-01-06"])
    data["instrument_id"] = "a"
    def leaked(_, frame):
        return frame[ev.KEYS].assign(value=frame.close.shift(-1))
    monkeypatch.setattr(ev, "calculate", leaked)
    with pytest.raises(AssertionError):
        ev.verify_time({}, data, leaked({}, data))
