"""Synthetic panels and a deterministic offline provider for the daily presets."""

import json

import numpy as np
import pandas as pd
import pytest
from coalpha.data import KEYS
from coalpha.factor import Factor
from coalpha.panel_mining import (
    BASE_FIELDS,
    PRESETS,
    TAIL_METRICS,
    PanelPrompts,
    _EventSandbox,
    destination,
    event_fitness,
    iter_frozen_values,
    load_panel,
    mine_panel,
    tail_fitness,
)
from coalpha.state import digest, read, write
from test_engine import ROOT
from test_panel_mining import PanelMock


@pytest.fixture
def daily(tmp_path):
    dates = pd.bdate_range("2017-12-28", periods=12)
    frame = pd.DataFrame({"date": dates.repeat(5), "instrument_id": list("abcde") * 12})
    for name in BASE_FIELDS:
        frame[name] = np.tile(np.arange(5.0, 0.0, -1.0), 12)
    frame["eligible"] = frame.instrument_id.ne("e")
    frame["forward_return"] = np.tile([-0.11, -0.09, 0.05, 0.08, 0.99], 12)
    frame["matured_on"] = frame.date + pd.Timedelta(days=2)
    frame.loc[frame.date == dates[-1], "matured_on"] = pd.NaT
    path = tmp_path / "daily.parquet"
    frame.sample(frac=1, random_state=17).to_parquet(path, index=False)
    return path, frame


@pytest.mark.parametrize("name", list(PRESETS))
def test_named_preset_keeps_history_and_hides_targets(daily, name):
    path, frame = daily
    dev = load_panel(ROOT, path, ROOT / f"configs/{name}.json")
    assert dev.config["preset"] == name
    assert dev.config["selection_mode"] == "composite_percentile"
    assert dev.config["max_pool_corr"] == 0.7 and not dev.config["use_mi"]
    assert dev.config["initial"] == 16 and dev.config["generations"] == 4
    assert dev.config["cost_bps"] == 0 and dev.config["k"] == 2
    assert set(dev.task.fields) == set(BASE_FIELDS)
    assert len(dev.inputs) == len(frame) and len(dev.labels) == 36
    assert dev.inputs.date.min().year == 2017 and dev.labels.date.min().year == 2018
    assert dev.labels.target.max() == 0.08
    prompt = PanelPrompts(dev.task, name)
    assert PRESETS[name] in prompt.system
    for hidden in ("matured_on", "forward_return", "eligible"):
        assert hidden not in prompt.system + json.dumps(dev.task.as_dict())
    if name == "left_tail_risk":
        assert dev.evidence["tail_events"] == 18
        assert tuple(dev.config["event_metrics"]) == TAIL_METRICS


@pytest.mark.parametrize(
    "bad", ["future", "unobserved", "extra", "classes", "threshold", "floor", "name"]
)
def test_reject_non_physical_cutoff_and_bad_risk_contract(daily, tmp_path, bad):
    path, frame = daily
    schema = read(ROOT / "configs/left_tail_risk.json")
    if bad == "future":
        frame.loc[0, "date"] = pd.Timestamp("2024-01-01")
    elif bad == "unobserved":
        frame.loc[0, "matured_on"] = pd.Timestamp("2024-01-01")
    elif bad == "extra":
        frame["undeclared"] = 1.0
    elif bad == "classes":
        frame["forward_return"] = 0.0
    elif bad == "threshold":
        schema["tail_threshold"] = 0.1
    elif bad == "floor":
        schema["floors"][1][1] = 0.5
    else:
        schema["preset"] = "alternate"
    frame.to_parquet(path, index=False)
    contract = tmp_path / "config.json"
    write(contract, schema)
    with pytest.raises(ValueError):
        load_panel(ROOT, path, contract)


def test_tail_direction_ties_threshold_and_annual_lift():
    # Two dates in year 1 ordered correctly after sign flip and one in
    # year 2 reversed; one additional date contains only safe observations.
    dates = pd.to_datetime(["2018-02-01", "2018-02-02", "2019-02-01", "2019-02-02"])
    x = pd.DataFrame(
        {
            "date": dates.repeat(4),
            "instrument_id": list("abcd") * 4,
            "value": [4.0, 3.0, 2.0, 1.0] * 2 + [1.0, 2.0, 3.0, 4.0] * 2,
        }
    )
    y = x[KEYS].assign(target=[-0.10, -0.07, -0.05, 0.04] * 3 + [0.03] * 4)
    out = tail_fitness(x, y, 2)
    assert out["direction"] == -1 and out["event_days"] == 4 and out["mixed_days"] == 3
    assert out["universe_avoidance"] == pytest.approx(0.625)
    assert out["topk_avoidance"] == pytest.approx(0.75)
    assert out["score"]["topk_avoidance_lift"] == pytest.approx(0.125)
    assert out["score"]["tail_auc"] == pytest.approx(2 / 3)
    assert out["score"]["annual_sign_rate"] == 0.5
    assert out["annual_avoidance_lift"] == {"2018": 0.5, "2019": -0.25}
    tie = x.iloc[:8].copy()
    tie["value"] = [1.0, 2.0, 2.0, 3.0] * 2
    assert tail_fitness(tie, y.iloc[:8], 2)["score"]["tail_auc"] == pytest.approx(0.875)
    with pytest.raises(ValueError, match="informative"):
        tail_fitness(x, y.assign(target=0.01), 2)


class MockProvider(PanelMock):
    def chat(self, system, body, identity, **kwargs):
        assert not any(s in system + body for s in ("forward_return", "matured_on", "eligible"))
        self.seen.append(body)
        text = "Simple test"
        if kwargs["json_mode"]:
            reply = json.loads(body.splitlines()[-1])["required_response"]
            for item in reply.get("factors", []):
                assert "fields" not in item
                item.update(expected_sign=-1, code="def f(df):\n    return df['volume']")
            for item in reply.get("reviews", []):
                item.update(verdict="PASS", reason="Test review")
            for item in reply.get("analyses", []):
                item["analysis"] = "Test analysis"
            text = json.dumps(reply)
        request = digest(identity)
        return {"text": text, "complete": True}, {
            "request_hash": request,
            "response_id": request,
            "model": "fixture",
        }


class Worker:
    def probe(self):
        return "VERIFIED"

    def compute(self, spec, frame):
        assert not {"forward_return", "eligible", "matured_on"}.intersection(frame)
        return frame[KEYS].assign(value=frame.volume)

    def validate_values(self, spec, frame, **_):
        # Off-universe rows and pre-window history must still reach the worker.
        assert len(frame) == 60
        return self.compute(spec, frame), {"test_only": True}


def test_eligible_projection_and_minimum_coverage(daily):
    path, _ = daily
    dev = load_panel(ROOT, path, ROOT / "configs/left_tail_risk.json")
    spec = Factor(
        "def f(df): return df.volume",
        "fixture",
        ("volume",),
        1,
        dependency="finite",
        stock_scope="instrument",
    )
    adapter = _EventSandbox(Worker(), dev)
    projected, stats = adapter.validate_values(spec, dev.inputs)
    assert len(projected) == len(dev.labels)
    assert stats["eligible_coverage"] == 1
    frame = dev.inputs.copy()
    frame.loc[dev.labels.index[:14], "volume"] = np.nan
    with pytest.raises(ValueError, match="coverage"):
        adapter.validate_values(spec, frame)
    with pytest.raises(ValueError, match="order"):
        adapter.compute(spec, dev.inputs.iloc[::-1])


@pytest.mark.parametrize("preset", list(PRESETS))
def test_frozen_value_replay_has_no_label_or_learning_access(daily, tmp_path, preset):
    path, frame = daily
    write(tmp_path / "configs/profiles.json", read(ROOT / "configs/profiles.json"))
    provider = MockProvider()
    result = mine_panel(
        tmp_path,
        path,
        ROOT / f"configs/{preset}.json",
        "fixture",
        client=provider,
        sandbox=Worker(),
    )
    assert result["status"] == "COMPLETE" and result["candidates"] == 1
    calls = len(provider.seen)
    out = destination(tmp_path, "fixture")
    frozen = read(out / "frozen.json")
    raw = frame[KEYS + list(BASE_FIELDS)]

    def replay(inputs):
        return list(iter_frozen_values(tmp_path, "fixture", inputs, sandbox=Worker()))

    key, values = replay(raw)[0]
    assert key == frozen[0]["export_id"] != frozen[0]["factor_id"]
    assert list(values) == KEYS + ["value"]
    np.testing.assert_allclose(values.value, -frame.volume)
    assert len(provider.seen) == calls and not (out / "values").exists()
    with pytest.raises(ValueError, match="unlabelled"):
        replay(frame)
    with pytest.raises(ValueError, match="duplicate"):
        replay(pd.concat([raw, raw.iloc[:1]], ignore_index=True))
    frozen[0]["direction"] = 1
    write(out / "frozen.json", frozen)
    pool = read(out / "candidate_pool.json")
    pool[0]["direction"] = 1
    write(out / "candidate_pool.json", pool)
    with pytest.raises(ValueError, match="orientation"):
        replay(raw)


@pytest.mark.parametrize("function", [event_fitness, tail_fitness])
@pytest.mark.parametrize("loss", ["constant", "missing", "absent"])
def test_signal_cannot_remove_unsuccessful_years_from_denominator(function, loss):
    dates = pd.to_datetime(
        [f"{year}-03-{day:02d}" for year in range(2018, 2024) for day in (1, 2)]
    )
    values = pd.DataFrame(
        {
            "date": dates.repeat(4),
            "instrument_id": list("abcd") * 12,
            "value": [0.0] * 40 + [1.0, 2.0, 3.0, 4.0] * 2,
        }
    )
    labels = values[KEYS].assign(target=[-0.11, -0.08, 0.02, 0.03] * 12)
    if loss == "missing":
        values.loc[:39, "value"] = np.nan
    elif loss == "absent":
        values = values.iloc[40:]
    # Two observations in another year do not form an eligible cross-section.
    thin = labels.iloc[:2].assign(date=pd.Timestamp("2017-03-01"))
    labels = pd.concat([labels, thin], ignore_index=True)
    result = function(values, labels, 2)
    assert result["score"]["annual_sign_rate"] == pytest.approx(1 / 6)
    assert result["eligible_years"] == 6 and result["evaluated_years"] == 1
    assert result["year_coverage"] == pytest.approx(1 / 6)
    assert result["eligible_days"] == 12 and result["event_days"] == 2
    assert result["day_coverage"] == pytest.approx(1 / 6)
    assert result["eligible_days_by_year"] == {str(y): 2 for y in range(2018, 2024)}
    assert result["evaluated_days_by_year"] == {
        str(y): (2 if y == 2023 else 0) for y in range(2018, 2024)
    }


def test_multi_input_repair_never_silently_adds_fields(daily):
    from coalpha.contracts import bind_proposals
    from coalpha.panel_mining import _check_declared_reads

    dev = load_panel(ROOT, daily[0], ROOT / "configs/left_tail_risk.json")
    code = """def signal(x):
    h=x[['open','close']].max(axis=1)
    return (h - x.low) * x['volume']
"""

    def bind(code, **kw):
        reply = json.dumps({"code": code, **kw})
        return Factor.from_dict(bind_proposals(reply, dev.task, ["f"])["f"])

    incomplete = bind(code, fields=["open"])
    with pytest.raises(ValueError, match="Undeclared input reads: close, low, volume"):
        _EventSandbox(Worker(), dev).validate_values(incomplete, dev.inputs)
    inferred = bind(code)
    assert set(inferred.fields) == {"open", "low", "volume", "close"}
    _check_declared_reads(inferred)
    with pytest.raises(ValueError, match="outside"):
        _check_declared_reads(bind("def f(x): return x['forward_return']", fields=["open"]))
