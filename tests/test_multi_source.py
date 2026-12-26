"""Offline safety and measurement checks. No billing or private market files required."""

import json

import numpy as np
import pandas as pd
import pytest
from coalpha.state import file_hash, freeze, read
from studies.multi_source import language, mine, provider, publish, score


def proposal(expr):
    return {
        "expression": expr,
        "mechanism": "Financed demand can strengthen relative demand.",
        "expected_sign": 1,
    }


def test_expression_lineage():
    expr = "(financing_buy_value-financing_repayment_value)/(financing_buy_value+financing_repayment_value)"
    spec, steps = language.bind(proposal(expr), language.task("C").fields)
    assert spec.expected_sign == 1 and spec.window == 1
    assert len(spec.fields) == 2 and len(steps) == 3 and expr in spec.code
    assert spec.stock_scope == "instrument"
    assert set(language.allowed("CV")) == set(mine.FIELDS["C"]) | set(mine.FIELDS["V"])


@pytest.mark.parametrize(
    "expr",
    [
        "financing_balance",
        "financing_balance-financing_balance",
        "financing_balance*0.5",
        "financing_balance/(financing_buy_value+1)",
        "financing_buy_value/securities_lending_balance_volume/financing_buy_value/financing_balance",
        "financing_buy_value + securities_lending_balance_volume",
        "financing_buy_value + target",
        "financing_buy_value + free_float_market_cap",
        "financing_buy_value ** financing_balance",
        "financing_buy_value.shift(-1) / financing_balance",
        "(financing_buy_value+financing_balance)/(industry_financing_buy+industry_financing_repayment)",
    ],
)
def test_reject_nonlocal_or_excessive_formula(expr):
    with pytest.raises(ValueError):
        language.bind(proposal(expr), language.task("C").fields)


def test_reject_undeclared_or_ambiguous_sign():
    for sign in [0, None, True, "1", 1.0]:
        with pytest.raises(ValueError):
            language.bind(
                proposal("financing_buy_value/financing_balance") | {"expected_sign": sign},
                language.task("C").fields,
            )


def test_old_inputs_do_not_get_reintroduced(monkeypatch):
    monkeypatch.setattr(mine, "run_sandbox", lambda *a, **kw: pytest.fail("unnecessary worker"))
    row, vec = mine.local(
        "test", 0, proposal("up_min_volume/down_min_volume"), "B", "test", None
    )
    assert vec is None and row["status"] == "LOCAL_REJECT"


def univariate():
    keys = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=10), list("ABCDEFG")], names=mine.KEYS
    )
    return pd.Series(np.tile(np.arange(1.0, 8.0), 10), index=keys, name="value")


def test_cross_agent_before_review():
    vector = univariate()
    rows = []
    prior = {"first": vector}
    for i, other in enumerate((-vector, np.log1p(vector), 1 / vector)):
        row = {"candidate_id": str(i)}
        mine.screen(row, other, prior)
        assert row["status"] == "MONOTONIC_DUPLICATE" and row["nearest"]["rho"] > 0.999
        rows.append(row)
    mine.check_reviews(
        None,
        "next",
        language.task("C"),
        rows,
        request=lambda *_: pytest.fail("duplicate consumed reviewer"),
    )


def test_both_reviewers_and_binding():
    spec = language.task("C")
    item = proposal("financing_buy_value/financing_balance")
    proposal_spec, _ = language.bind(item, spec.fields)
    definition = proposal_spec.registered()
    row = mine.identity("first", proposal_spec.code, spec, definition) | {
        "status": "LOCAL_PASS",
        "expression": item["expression"],
        "definition": definition,
    }
    roles = []

    def request(client, actor, role, spec, prompt):
        roles.append(role)
        assert item["expression"] in prompt
        return json.dumps(
            {
                "reviews": [
                    {
                        "slot_index": 0,
                        "verdict": "PASS",
                        "reason": "consistent",
                        "target_role": "STOCK_FORWARD_RETURN",
                        "inputs_are_expert_returns": False,
                    }
                ]
            }
        ), "hash"

    mine.check_reviews(None, "test", spec, [row], request=request)
    assert roles == list(language.ROLES) and row["status"] == "REVIEWED"
    row["status"] = "LOCAL_PASS"
    mine.check_reviews(None, "test", spec, [row], request=lambda *_: ('{"reviews":[]}', "hash"))
    assert row["status"] == "INVALID_REVIEW"


def test_orientation_is_fixed_and_five_names_required():
    values = univariate().reset_index()
    frame = values.rename(columns={"value": "target"}).assign(tradable=True)
    report = score.metrics(frame, values, 1, mine.TRAIN)
    assert report["status"] == "PASS" and report["head_pair_accuracy"] == 1
    assert report["head_pairs"] == 100 and report["ndcg_at_2"] == 1
    opposite = score.metrics(frame, values, -1, mine.TRAIN)
    assert opposite["status"] == "SIGN_CONTRADICTION" and opposite["rank_ic"] < 0
    assert opposite["head_pair_accuracy"] == 0
    frame.loc[frame.instrument_id.gt("D"), "tradable"] = False
    assert score.metrics(frame, values, 1, mine.TRAIN)["status"] == "NO_DATES"


def test_missing_or_equal_pool_correlation_blocks(monkeypatch):
    def make(key):
        return {
            "id": key,
            "short_id": key,
            "train": {
                "status": "PASS",
                "head_pair_accuracy": 0.51,
                "ndcg_at_2": 0.5,
                "rank_ic": 0.02,
            },
            "validation": {"status": "PASS"},
        }

    for value, n, expected in [(None, 0, 1), (0.6, 10, 1), (0.599, 10, 2)]:
        monkeypatch.setattr(score, "daily_spearman", lambda *a, v=value, d=n, **kw: (v, d))
        rows = [make("A"), make("B"), make("C")]
        rows[2]["validation"]["status"] = "HEAD"
        chosen, _ = score.choose(rows, {s: None for s in "ABC"})
        assert len(chosen) == expected and chosen[0]["id"] == "A"
        assert rows[2]["status"] == "HEAD"


def test_physical_whitelist_with_no_targets_in_training(tmp_path, monkeypatch):
    monkeypatch.setattr(mine, "WORK", tmp_path)
    fields = {"C": mine.FIELDS["C"]}
    monkeypatch.setattr(mine, "FIELDS", fields)
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2022-01-04"]),
            "instrument_id": ["X", "Y"],
            "tradable": True,
            "target": 0.1,
            "matured_on": pd.to_datetime(["2020-01-03", "2022-01-06"]),
        }
    )
    frame = frame.assign(**dict.fromkeys(fields["C"], 1.0))
    path = tmp_path / "C.parquet"
    frame.to_parquet(path, index=False)
    freeze(tmp_path / "inputs.json", {"panels": {"C": file_hash(path)}})
    train = mine.panel()
    assert len(train) == 1 and set(train) == set(mine.KEYS) | set(fields["C"])
    assert len(mine.panel(training=False)) == 2
    frame.assign(unknown=1).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="vocabulary"):
        mine.panel()
    frame.assign(date=pd.Timestamp("2024-01-01")).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="cutoff"):
        mine.panel()


def test_proof_before_publication(tmp_path, monkeypatch):
    prefix = univariate().reset_index()
    current = pd.concat(
        [prefix, prefix.assign(date=pd.Timestamp("2025-01-01"))], ignore_index=True
    )
    publish.same_prefix(current, prefix)
    current.loc[0, "value"] = np.nan
    with pytest.raises(AssertionError):
        publish.same_prefix(current, prefix)
    monkeypatch.setattr(
        publish, "load_inputs", lambda *_: pytest.fail("unexpected future read")
    )
    target = tmp_path / "hand-off"
    manifest = publish.publish([], target)
    assert (
        read(target / "manifest.json")
        == manifest
        == {"columns": publish.COLUMNS, "factors": []}
    )
    assert target.stat().st_mode & 0o777 == 0o555
    assert (target / "manifest.json").stat().st_mode & 0o777 == 0o444
    with pytest.raises(ValueError):
        publish.publish([], target)
    target.chmod(0o700)


def test_quota_and_model_scopes(monkeypatch):
    from types import SimpleNamespace

    from coalpha.state import Blocked

    assert provider.scope(provider.PRO) != provider.scope(provider.FLASH)
    client = SimpleNamespace(
        chat=None,
        config=SimpleNamespace(
            endpoint="https://example.invalid", model=provider.PRO, key="offline"
        ),
    )
    monkeypatch.setattr(provider, "totals", lambda: {provider.PRO: provider.LIMIT})
    with pytest.raises(Blocked, match="ATTEMPT_LIMIT"):
        provider.Meter(client, lambda *_: pytest.fail("unexpected network call")).check()
