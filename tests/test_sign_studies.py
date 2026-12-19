"""Synthetic split-study checks. No client, model or market input is needed."""

import numpy as np
import pandas as pd
import pytest
from coalpha.state import digest, file_hash, read, write
from studies.full_market import evaluate as market
from studies.full_market import freeze as library
from studies.full_market import mine as market_mine
from studies.full_market.freeze import screen
from studies.intraday import evaluate as event
from studies.intraday import mine as event_mine


@pytest.mark.parametrize("study", [market_mine, event_mine])
def test_new_protocol_isolated_from_unsigned_archive(study):
    assert digest(read(study.HERE / "protocol.json")) == digest(study.PLAN)
    assert digest(study.PLAN) != digest(study.SIGNED_PLAN)
    assert study.SIGNED_PLAN["enforce_expected_sign"] is True
    assert study.SIGNED_PLAN["deferred_fitness"] is True
    assert study.SIGNED_WORK == study.WORK / "signed-v1"
    assert study.SIGNED_HERE == study.HERE / "signed-v1"
    assert study.SIGNED_SCOPE != study.SCOPE
    assert "expected_sign" in study.MarketPrompts().extra


def _summary(raw):
    primary = {
        "rank_ic": raw,
        "ic": 0.02,
        "rank_icir": 0.1,
        "valid_dates": 1250,
        "coverage": 0.92,
        "value_coverage": 0.92,
    }
    return {
        "train": {"target_5": primary, "target_10": {"rank_ic": 0.93}},
        "validation": {"target_5": primary.copy()},
    }


@pytest.mark.parametrize("sign", [1, -1])
def test_market_train_sign_controls_admission(sign):
    raw = -0.05 * sign
    m = market.orient(_summary(raw), sign)
    assert m["train"]["target_5"]["rank_ic"] == raw
    assert m["direction"] is None
    assert m["sign_status"] == screen(m) == "SIGN_CONTRADICTION"
    # Even a tampered positive status cannot bypass the training gate.
    forged = m | {"direction": -sign, "sign_status": "PASS"}
    assert screen(forged) == "SIGN_CONTRADICTION"
    good = market.orient(_summary(raw), -sign)
    assert good["direction"] == -sign and screen(good) == "PASS"
    assert screen(good | {"direction": sign}) == "SIGN_UNVERIFIED"
    good["validation"]["target_5"]["rank_ic"] *= -1
    assert screen(good) == "SIGN"
    assert good["direction"] == -sign


@pytest.mark.parametrize("raw", [0.0, None, np.inf, -np.inf, np.nan])
def test_uninformative_training_cannot_be_oriented(raw):
    m = market.orient(_summary(raw), 1)
    assert screen(m) == "SIGN_UNVERIFIED"
    assert m["direction"] is None
    report = {"expected_sign": 1, "train": {"direction": 1, "original": {"rank_ic": raw}}}
    assert event.sign_gate(report) == "SIGN_UNVERIFIED"


@pytest.mark.parametrize("declared", [None, True, 1.0, 0, "1"])
def test_missing_or_invalid_declaration_rejected(declared):
    m = market.orient(_summary(0.05), declared)
    assert m["direction"] is None and screen(m) == "SIGN_UNVERIFIED"
    legacy = market.orient(_summary(-0.05), None, enforce_expected_sign=False)
    assert legacy["direction"] == -1 and "expected_sign" not in legacy
    assert screen(legacy, enforce_expected_sign=True) == "SIGN_UNVERIFIED"


@pytest.fixture
def observations(monkeypatch, tmp_path):
    monkeypatch.setattr(event, "PANEL", tmp_path / "development.parquet")
    monkeypatch.setattr(event, "WORK", tmp_path)
    monkeypatch.setattr(event, "PLAN", event_mine.SIGNED_PLAN)
    monkeypatch.setattr(event, "calculate", lambda _, x: x[event.KEYS].assign(value=x.am_ret))

    def build(declared, train, valid):
        row = {"factor_id": digest("example"), "definition_hash": digest(["example", declared])}
        if declared is not None:
            row["expected_sign"] = declared
        panel = pd.DataFrame(
            {
                "date": pd.to_datetime(["2021-01-04", "2022-01-04"]).repeat(4),
                "instrument_id": list("abcd") * 2,
                "tradable": True,
                "am_ret": [1, 2, 3, 4] * 2,
                "target": train + valid,
            }
        )
        panel.to_parquet(event.PANEL, index=False)
        return row, panel

    return build


UP = [1, 2, 3, 4]
DOWN = UP[::-1]


@pytest.mark.parametrize(
    "sign,training,reason",
    [
        (1, DOWN, "SIGN_CONTRADICTION"),
        (-1, UP, "SIGN_CONTRADICTION"),
        (1, [2, 4, 1, 3], "SIGN_UNVERIFIED"),
        (-1, [1] * 4, "SIGN_UNVERIFIED"),
        (None, UP, "SIGN_UNVERIFIED"),
    ],
)
def test_event_training_rejections_cannot_enter_validation(
    observations, sign, training, reason
):
    row, panel = observations(sign, training, UP)
    result = event.measure(row, panel)
    assert result["reason"] == reason and "validation" not in result
    assert result.get("train", {}).get("direction") is None
    assert "score" not in result.get("train", {})
    if reason == "SIGN_CONTRADICTION":
        assert result["train"]["original"]["rank_ic"] == -sign
    result["reason"] = "eligible"
    assert event.choose([result], pd.MultiIndex.from_frame(panel[event.KEYS])) == []
    assert result["reason"] == reason


@pytest.mark.parametrize("sign,training", [(1, UP), (-1, DOWN)])
def test_event_success_rechecks_cached_and_frozen_directions(observations, sign, training):
    row, panel = observations(sign, training, training)
    result = event.measure(row, panel)
    assert result["reason"] == "eligible"
    assert result["train"]["direction"] == result["validation"]["direction"] == sign
    assert event.measure(row, panel) == result
    idx = pd.MultiIndex.from_frame(panel[event.KEYS])
    assert event.choose([result], idx) == [row["factor_id"]]
    assert result["reason"] == "frozen"
    result["reason"] = "eligible"
    result["train"]["direction"] = -sign
    write(event.WORK / "metrics" / (row["factor_id"] + ".json"), result)
    with pytest.raises(ValueError, match="Cached receipt"):
        event.measure(row, panel)
    assert not event.choose([result], idx)
    assert result["reason"] == "SIGN_UNVERIFIED"


def test_event_validation_never_reorients(observations):
    row, panel = observations(-1, DOWN, UP)
    result = event.measure(row, panel)
    assert result["reason"] == "direction"
    assert result["validation"]["direction"] == -1
    assert result["validation"]["score"]["rank_ic"] == -1


def test_all_conflicts_leave_a_registry_but_no_lock(monkeypatch, tmp_path):
    layer, agent = library.AGENTS[0]
    for field, value in {
        "AGENTS": [(layer, agent)],
        "LAYERS": {agent: layer},
        "WORK": tmp_path,
        "SIGNED_HERE": tmp_path,
        "SIGNED_OUT": tmp_path / "public",
        "usage": dict,
        "checked_trial": read,
        "PANEL": tmp_path / "development.parquet",
    }.items():
        monkeypatch.setattr(library, field, value)
    library.PANEL.touch()
    (tmp_path / "search.closed").touch()
    write(tmp_path / "protocol.json", library.PLAN)
    write(
        tmp_path / "identity.json",
        {
            "panel": file_hash(library.PANEL),
            "model": library.MODEL,
            "plan": digest(library.PLAN),
            "scope": library.SCOPE,
        },
    )
    label = ["initial", layer, agent]
    folder = tmp_path / "agents" / agent
    count = library.PLAN["candidates_per_agent"]
    write(folder / "batches" / "batch.json", {"label": label, "requested_count": count})
    (tmp_path / "raw").mkdir()
    reviews = {}
    for i in range(count):
        key = digest([*label, i])
        row = {
            "factor_id": key,
            "source_hash": digest(i),
            "definition_hash": digest([i]),
            "agent": agent,
            "expected_sign": 1,
            "status": "EVALUATED",
        }
        write(folder / "trials" / (key + ".json"), row)
        raw = tmp_path / "raw" / (key + ".parquet")
        raw.touch()
        report = market.orient(_summary(-0.05), 1)
        write(tmp_path / "metrics" / (key + ".json"), row | report | {"sha256": file_hash(raw)})
        reviews[key] = {"verdict": "PASS", "explanation_zh": "合成样本"}
    write(tmp_path / "semantics.json", reviews)
    with pytest.raises(ValueError, match="No qualified"):
        library.main()
    assert not (library.SIGNED_OUT / "frozen.json").exists()
    assert (
        pd.read_csv(library.SIGNED_OUT / "attempts.csv").decision.tolist()
        == ["SIGN_CONTRADICTION"] * count
    )
