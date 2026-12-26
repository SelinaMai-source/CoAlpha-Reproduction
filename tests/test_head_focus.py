"""Offline tests for the masked head-ranking experiment."""

from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest
from coalpha.state import Blocked, digest, file_hash, freeze, read
from studies.head_focus import mine, score
from studies.head_focus.evolve import choose
from studies.head_focus.metrics import gate, orthogonal, split_stats, training_order
from studies.head_focus.panel import FIELDS, KEYS, prepare_year


def test_vocabulary_disjoint_and_head_objective():
    prohibited = {
        "target",
        "matured_on",
        "tradable",
        "date",
        "instrument_id",
        "touch_limit_mins",
        "first_touch_limit_frac",
        "non_limit_mins_after_first",
    }
    assert set(FIELDS["A"]).isdisjoint(FIELDS["B"])
    for c in FIELDS:
        assert set(mine.task_for(c).fields) == set(FIELDS[c])
        assert prohibited.isdisjoint(FIELDS[c])
        prompt = mine.HeadPrompts(c)
        assert "top-five" in prompt.system and "NDCG@2" in prompt.system
        assert "Avoid generic reversal" in prompt.extra
    assert mine.PLAN["pre_review_max_abs_spearman"] == 0.90
    assert mine.PLAN["enforce_expected_sign"] is True


def test_exclude_immature_label_and_protect_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(mine, "WORK", tmp_path)
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-12-31", "2022-01-03"]),
            "instrument_id": "A",
            "target": 0.1,
            "tradable": True,
            "matured_on": pd.to_datetime(["2022-01-04", "2022-01-05"]),
        }
    )
    for c in FIELDS["A"]:
        data[c] = 1.0
    path = tmp_path / "A.parquet"
    data.to_parquet(path, index=False)
    freeze(tmp_path / "inputs.json", {"panels": {"A": file_hash(path)}})
    train = mine.panel("A", training=True)
    assert len(train) == 1 and "target" not in train and "matured_on" not in train
    with pytest.raises(ValueError, match="Immature"):
        mine.panel("A", training=False)
    data.assign(target=0.2).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="changed"):
        mine.panel("A", training=True)


def test_historical_premium_stays_inside_history_and_flow_obeys_release(tmp_path):
    days = pd.bdate_range("2020-01-02", periods=62)
    keys = pd.DataFrame({"trade_date": days.date, "instrument_id": "A"})
    close = np.full(62, 10.0)
    close[[0, 2, -1]] = 11
    opens = np.full(62, 10.0)
    opens[[1, 3, -1]] = [50, 10.3, 1000]
    tables = {
        "trade_calendar": keys.assign(exchange="XSHG"),
        "daily_raw": keys.assign(
            open=opens,
            close=close,
            limit_up=11,
            paused=False,
            amount=100,
            volume=10,
            pre_close=10,
        ),
        "daily_post_adjusted": keys.assign(close_post=close),
        "daily_money_flow": keys.assign(
            available_at=days[-1].date(),
            main_net_inflow=5,
            retail_net_inflow=-5,
            turnover_value=100,
        ),
    }
    for name, frame in tables.items():
        d = tmp_path / name / "year=2020"
        d.mkdir(parents=True)
        frame.to_parquet(d / "part.parquet", index=False)
    d = tmp_path / "minute_bars" / ("trade_date=" + str(days[-1].date()))
    d.mkdir(parents=True)
    times = days[-1] + pd.to_timedelta(np.arange(390, 420), unit="m")
    minutes = pd.DataFrame(
        {
            "trade_date": days[-1].date(),
            "instrument_id": "A",
            "bar_time": times,
            "event_available_at": times,
            "close": 11,
            "amount": np.arange(1, 31),
        }
    )
    minutes.to_parquet(d / "part.parquet", index=False)
    event = keys.tail(1).rename(columns={"trade_date": "date"})
    with duckdb.connect(":memory:") as db:
        parts, count = prepare_year(db, tmp_path, [tmp_path], event, 2020)
        with pytest.raises(ValueError):
            prepare_year(db, tmp_path, [tmp_path], event, 2024)
    assert parts["A"].premium_60.item() == pytest.approx(0.03)
    assert parts["B"].early_tail_amount.item() == 120
    assert parts["B"].late_tail_amount.item() == 345
    assert count == 0 and parts["B"].prev_main_flow.item() == 0


def row(key, head, ndcg, rank):
    return {
        "id": key,
        "train": {
            "head_pair_accuracy": head,
            "ndcg_at_2": ndcg,
            "rank_ic": rank,
            "coverage": 0.9,
            "day_coverage": 1.0,
            "sign_gate": "PASS",
        },
    }


def test_parent_head_priority_and_holdout_independence():
    leader = row("a", 0.52, 0.7, 0.001)
    leader["validation"] = {"head_pair_accuracy": 0.1}
    weak = row("b", 0.49, 0.5, 0.09)
    weak["validation"] = {"head_pair_accuracy": 1.0}
    assert choose([weak, leader]) == "a"
    leader["train"]["sign_gate"] = "SIGN_CONTRADICTION"
    assert choose([weak, leader]) == "b"
    assert choose([leader]) is None
    assert training_order([weak, row("a", 0.49, 0.5, 0.09)])[0]["id"] == "a"


def test_head_and_correlation_are_strict():
    obj = row("a", 0.505, 0.5, 0.01)
    obj["validation"] = obj["train"].copy()
    assert gate(obj) == "HEAD_train"
    obj["train"]["head_pair_accuracy"] = 0.506
    assert gate(obj) == "HEAD_validation"
    obj["validation"]["head_pair_accuracy"] = 0.506
    assert gate(obj) == "PASS"
    assert not orthogonal({}) and not orthogonal({"x": {"mean_abs": None}})
    assert not orthogonal({"x": {"mean_abs": 0.60}})
    assert orthogonal({"x": {"mean_abs": 0.59999}})


def test_reversed_validation_is_a_rejection_with_fixed_direction():
    dates = [
        *pd.bdate_range("2020-04-01", periods=10),
        *pd.bdate_range("2022-04-01", periods=10),
    ]
    base = pd.DataFrame(
        [(d, str(i), i if d.year < 2022 else -i) for d in dates for i in range(6)],
        columns=KEYS + ["target"],
    )
    base["tradable"] = True
    values = base[KEYS].assign(value=np.tile(np.arange(6), len(dates)))
    out = split_stats(base, values, 1)
    assert out["train"]["head_pair_accuracy"] == 1.0
    assert out["validation"]["head_pair_accuracy"] == 0.0
    assert out["validation"]["rank_ic"] == pytest.approx(-1)
    assert gate(out) == "DIRECTION_validation"


def meter(usage):
    return {
        "isValid": True,
        "unit": "USD",
        "daily_usage": [{"date": "2020-01-01"}],
        "subscription": {
            **{k + "_limit_usd": 500 for k in ("daily", "weekly", "monthly")},
            **{k + "_usage_usd": usage for k in ("daily", "weekly", "monthly")},
        },
        "model_stats": [
            {"model": mine.PRO, "requests": 10, "actual_cost": 150},
            {"model": mine.FLASH, "requests": 857, "actual_cost": 428},
        ],
    }


def test_meter_lag_cannot_admit_extra_requests(tmp_path):
    today = "2020-01-01"
    mine.conservative(meter(450), today, {mine.PRO: 0, mine.FLASH: 0}, tmp_path)
    cap = mine.conservative(meter(480), today, {mine.PRO: 3, mine.FLASH: 0}, tmp_path)
    assert cap["subscription"]["daily_usage_usd"] == 495
    assert mine.allowed(cap, mine.PRO) == 0 and mine.allowed(cap, mine.FLASH) == 8
    blocked = mine.conservative(meter(480), today, {mine.PRO: 3, mine.FLASH: 10}, tmp_path)
    with pytest.raises(Blocked, match="API_RATE_LIMITED"):
        mine.allowed(blocked, mine.FLASH)
    with pytest.raises(Blocked, match="STALE_METER"):
        mine.conservative(meter(499), "2020-01-02", {mine.PRO: 0, mine.FLASH: 0}, tmp_path)


def test_read_only_resume_rejects_changed_prompt(tmp_path, monkeypatch):
    fake = SimpleNamespace(
        out=tmp_path / "agent",
        request_dir=tmp_path,
        task_spec=SimpleNamespace(hash="task"),
        config={"run_identity": "study", "model": mine.PRO},
    )
    label = ["initial", "A", "agent"]
    path = tmp_path / (digest(["agent", "study", label]) + ".json")
    freeze(path, {"prompt_sha256": digest("prompt"), "task_hash": "task", "step": label})
    before = file_hash(path)
    monkeypatch.setattr(mine, "restore", lambda *_: ({"complete": True, "text": "ok"}, {}))
    assert mine.ResumableSearch.ask(fake, label, "prompt") == ("ok", {})
    with pytest.raises(ValueError, match="Prompt changed"):
        mine.ResumableSearch.ask(fake, label, "different")
    assert before == file_hash(path)


def test_read_only_three_column_handoff(tmp_path, monkeypatch):
    work = tmp_path / "work"
    (work / "values").mkdir(parents=True)
    monkeypatch.setattr(score, "WORK", work)
    monkeypatch.setattr(score, "ROOT", work.parent / "repository")
    values = pd.DataFrame(
        {"date": pd.to_datetime(["2021-01-05"]), "instrument_id": ["a"], "value": [1.0]}
    )
    row = score.output_meta(
        {
            "short_id": "abcd1234",
            "id": "abcd1234abcd",
            "rows": 1,
            "oriented": True,
            "expected_sign": -1,
            "origin": "new_head_search",
        },
        values,
    )
    target = tmp_path / "external"
    score.publish(target, [row])
    try:
        assert target.stat().st_mode & 0o777 == 0o555
        assert all(p.stat().st_mode & 0o777 == 0o444 for p in target.iterdir())
        assert read(target / "manifest.json")["factors"] == [row]
        with pytest.raises(ValueError):
            score.publish(target, [row])
    finally:
        target.chmod(0o700)
