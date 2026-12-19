"""Directional integrity across scoring, candidate selection and legacy replay."""

import numpy as np
import pandas as pd
import pytest

from coalpha.fitness import expected_sign_status, signed
from coalpha.panel_mining import event_fitness, tail_fitness
from test_review_and_cycles import FakeClient, make_search

PROPOSAL = {"code": "def f(df):\n    return df.close", "fields": ["close"],
            "mechanism": "Price reversal predicts lower returns.", "window": 1, "expected_sign": -1}


@pytest.mark.parametrize("ic", [0, None, np.nan, -np.inf, True, "0.1"])
def test_no_evidence_is_not_positive(ic):
    assert expected_sign_status(1, ic) == "SIGN_UNVERIFIED"


@pytest.mark.parametrize("scorer", [signed, event_fitness, tail_fitness])
def test_negative_training_evidence_requires_prior_negative_hypothesis(scorer):
    keys = pd.MultiIndex.from_product([pd.date_range("2020-01-01", periods=4), list("abcde")],
                                      names=["date", "instrument_id"]).to_frame(index=False)
    x = keys.assign(value=np.tile(np.arange(5), 4))
    y = keys.assign(target=np.tile([.09, .04, .01, -.06, -.11], 4))
    args = {"use_mi": False} if scorer is signed else {"k": 2}
    result = scorer(x, y, enforce_expected_sign=True, expected_sign=1, **args)
    assert result["status"] == "SIGN_CONTRADICTION"
    assert result["original"]["rank_ic"] < 0
    assert "score" not in result and "direction" not in result
    assert scorer(x, y, enforce_expected_sign=True, expected_sign=-1, **args)["direction"] == -1
    assert scorer(x, y, **args)["direction"] == -1
    if scorer is event_fitness:
        with pytest.raises(ValueError, match="override"):
            scorer(x, y, direction=1, enforce_expected_sign=True, expected_sign=-1, **args)


def test_raw_training_sign_beats_oriented_score_and_rejects_reentry(tmp_path):
    hub = make_search(tmp_path, 2, FakeClient(), enable_llm_review=False)
    row = hub.check(["x"], PROPOSAL, "creative", (), "initial", {})
    assert row["status"] == "SIGN_CONTRADICTION"
    assert not hub.admissible(row) and not hub.freeze_pool([row], 1)
    assert hub.all_trials()[0]["status"] == "SIGN_CONTRADICTION"
    clean = hub.check(["y"], PROPOSAL | {"expected_sign": 1}, "creative", (), "initial", {})
    assert hub.admissible(clean)
    assert not hub.admissible(clean | {"direction": -1})
    assert not hub.admissible(clean | {"expected_sign": -1})


def test_preflight_cannot_enter_measured_pool(tmp_path):
    hub = make_search(tmp_path, 2, FakeClient(), enable_llm_review=False, deferred_fitness=True)
    hub.fitness = lambda *_: {"stage": "preflight_only"}
    row = hub.check(["x"], PROPOSAL, "creative", (), "initial", {})
    assert row["stage"] == "preflight_only"
    assert not hub.admissible(row) and not hub.freeze_pool([row], 1)


def test_explicit_unsigned_legacy_search(tmp_path):
    hub = make_search(tmp_path, 2, FakeClient(), enable_llm_review=False, enforce_expected_sign=False)
    item = {k: v for k, v in PROPOSAL.items() if k != "expected_sign"}
    assert hub.admissible(hub.check(["x"], item, "creative", (), "initial", {}))


def test_unsigned_archive_counterfactual():
    """Retrospective annotations read from the original docstrings, never fitted signs."""
    from pathlib import Path
    from coalpha.state import read

    evidence = Path(__file__).resolve().parents[1] / "studies/intraday/evidence"
    prior = {"9171a2": 1, "5b1acb": -1, "75a180": 1, "66f57a": 1, "a6d247": 1, "06fb62": -1}
    scores = {r["id"]: r["train"]["original"]["rank_ic"] for r in read(evidence / "scores.json")
              if r["id"][:6] in prior}
    rejected = set()
    for item in read(evidence / "library.json"):
        key = item["candidate_id"]
        assert "expected_sign" not in item
        if expected_sign_status(prior[key[:6]], scores[key]) == "SIGN_CONTRADICTION":
            rejected.add(key[:6])
    assert rejected == {"9171a2", "5b1acb", "66f57a", "a6d247"}
