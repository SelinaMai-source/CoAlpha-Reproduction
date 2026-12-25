"""Offline controls for the disjoint masked panels. No provider needed."""

import json
import duckdb
import numpy as np
import pandas as pd
import pytest

from coalpha.factor import Factor
from coalpha.state import file_hash, freeze
from studies.intraday_v2.mine import check_inputs
from studies.masked_pro import __main__ as m
from studies.masked_pro.panel import FIELDS, KEYS, history
from studies.masked_pro.recover import decode
from studies.masked_pro.score import evaluate, export, select


def test_no_intersection_or_clock_fields():
    assert not set(FIELDS["A"]).intersection(FIELDS["B"])
    for channel in FIELDS:
        fields = m.task_for(channel).fields
        assert set(fields) == set(FIELDS[channel])
        for bad in (
            "first_touch_limit_frac",
            "touch_limit_mins",
            "target",
            "tradable",
            "matured_on",
        ):
            assert bad not in fields
        other = "first30m_amount" if channel == "A" else "prev_close"
        spec = Factor(
            f"def factor(df):\n    '''Flow.'''\n    return df['{other}']",
            "Flow",
            (other,),
            1,
            stock_scope="instrument",
            dependency="finite",
            expected_sign=1,
        )
        with pytest.raises(ValueError):
            check_inputs(spec, units=FIELDS[channel])


def test_prior_sixty_excludes_current_and_prior_61(tmp_path):
    dates = pd.bdate_range("2019-12-02", periods=66)
    key = pd.DataFrame(dict(trade_date=dates, instrument_id="M"))
    values = np.arange(len(key), dtype=float) + 1
    values[0] = values[-1] = 10000
    tables = dict(
        daily_raw=key.assign(
            volume=values,
            amount=values,
            paused=False,
            close=values,
            pre_close=values,
            limit_up=2 * values,
            limit_down=values / 2,
        ),
        daily_valuation=key.assign(available_at=dates, turnover_rate=values),
        daily_post_adjusted=key.assign(
            open_post=values, high_post=values, low_post=values, close_post=values
        ),
        trade_calendar=key.assign(exchange="XSHG"),
    )
    for name, table in tables.items():
        for y, part in table.groupby(table.trade_date.dt.year):
            directory = tmp_path / name / f"year={y}"
            directory.mkdir(parents=True)
            part.to_parquet(directory / "part.parquet", index=False)
    with duckdb.connect(":memory:") as db:
        result = history(db, tmp_path, key.tail(1).rename(columns={"trade_date": "date"}), 2020)
    assert result.prev_close.item() == 65
    assert result.high_60.item() == 65 and result.low_60.item() == 6
    assert result.amount_60.item() == np.mean(np.arange(6, 66))
    assert result.turnover_5.item() == 63


def sample():
    dates = pd.to_datetime(["2021-01-03", "2021-01-04", "2022-01-03", "2022-01-04"])
    frame = pd.MultiIndex.from_product([dates, list("ABCDEFG")], names=KEYS).to_frame(
        index=False
    )
    frame["tradable"] = True
    frame["target"] = np.tile(np.arange(7), 4) * 0.01
    frame["matured_on"] = frame.date + pd.Timedelta(2, unit="d")
    return frame


def test_only_physical_train_rows_and_labels_excluded(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "WORK", tmp_path)
    frame = sample()
    frame.loc[0, "tradable"] = False
    frame = frame.assign(**dict.fromkeys(FIELDS["B"], 1.0))
    p = tmp_path / "B.parquet"
    frame.to_parquet(p, index=False)
    freeze(tmp_path / "inputs.json", dict(panels={"B": file_hash(p)}))
    result = m.panel("B", training=True)
    assert set(result) == {*KEYS, *FIELDS["B"], "scope_member"}
    assert result.date.max().year == 2021 and len(result) == 13
    with pytest.raises(ValueError, match="Immature label"):
        m.panel("B", training=False)


def test_metadata_recovery_preserves_proposal():
    code = "def factor(df):\n    '''Amount.'''\n    return df['am_amount']"
    raw = json.dumps(
        {
            "factors": [
                dict(slot_index=0, code=code, expected_sign=-1, mechanism="mean reversion")
            ]
        }
    )
    malformed = raw.replace('"expected_sign"', r"\"expected_sign\"")
    result = decode(malformed, m.task_for("B"), ["x"])
    assert result["x"]["code"] == code and result["x"]["expected_sign"] == -1
    with pytest.raises(ValueError):
        decode(malformed.replace("-1", "0"), m.task_for("B"), ["x"])


def test_declared_direction_and_holdout_do_not_flip():
    data = sample()
    values = data[KEYS].assign(value=data.target)
    assert evaluate(data, values, 1)["reason"] == "eligible"
    assert evaluate(data, values, -1)["reason"] == "SIGN_CONTRADICTION_train"
    values.loc[data.date.dt.year == 2022, "value"] *= -1
    assert evaluate(data, values, 1)["reason"] == "SIGN_CONTRADICTION_validation"


def test_export_only_independent_oriented_scores(tmp_path):
    data = sample()
    values = data[KEYS].assign(value=data.target)
    scored = [
        (k, evaluate(data, values, 1) | dict(definition_hash=k), values) for k in ("a", "b")
    ]
    pool = select(scored, data.tradable)
    assert pool == ["a"] and scored[1][1]["reason"] == "correlation"
    hashes = export(scored, pool, tmp_path)
    assert len(hashes) == 1
    p = tmp_path / next(iter(hashes))
    assert list(pd.read_parquet(p)) == KEYS + ["value"]
    assert not p.stat().st_mode & 0o222 and hashes[p.name] == file_hash(p)
