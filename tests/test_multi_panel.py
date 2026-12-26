"""Synthetic tests for clocks, universes and the physical replay lock."""

import duckdb
import pandas as pd
import pytest
from studies.multi_source import source_audit
from studies.multi_source.panel import FIELDS, VISIBLE, enrich
from studies.multi_source.replay_panel import authorize


def test_multi_panel_clock_and_observed_subset():
    prev, now, later = pd.to_datetime(["2022-01-07", "2022-01-10", "2022-01-11"])
    stock = pd.DataFrame({"instrument_id": ["a", "b", "c", "d"]})
    keys = stock.assign(date=now)
    raw = stock.assign(
        trade_date=now,
        close=[11.0, 10.0, 11.0, 10.0],
        limit_up=11.0,
        amount=100.0,
        pre_close=10.0,
        paused=False,
        source_updated_at=[now, now, later, now],
    )
    sector = stock.assign(
        effective_from=prev,
        effective_to=pd.NaT,
        known_at=[prev, prev, prev, later],
        source_updated_at=prev,
        industry_id="X",
    )
    financing = stock.assign(
        trade_date=prev,
        financing_buy_value=[30.0, 5.0, 88.0, 9.0],
        financing_balance=200.0,
        financing_repayment_value=7.0,
        securities_lending_balance_volume=9.0,
        available_at=[now, prev, prev, later],
        source_updated_at=[now, prev, later, now],
    )
    valuation = stock.assign(
        trade_date=prev,
        free_float_market_cap=33.0,
        turnover_rate=0.05,
        pe_ttm=[4.0, 4.0, -2.0, 8.0],
        pb=[1.0, 3.0, 2.0, 4.0],
        available_at=prev,
        source_updated_at=[now, prev, now, later],
    )
    with duckdb.connect() as db:
        db.execute("set TimeZone='Asia/Shanghai'")
        db.register(
            "trade_calendar",
            pd.DataFrame({"trade_date": [prev, now, later], "exchange": "XSHG"}),
        )
        db.register("members", sector)
        db.register("daily_raw", raw)
        db.register("daily_margin", financing)
        db.register("daily_valuation", valuation)
        sample = enrich(db, keys)
        assert sample.industry_limit_count.tolist()[:3] == [1.0, 1.0, 1.0]
        assert sample.industry_mean_return.iloc[0] == pytest.approx(0.05)
        assert sample.industry_total_amount.iloc[0] == 200
        assert pd.isna(sample.industry_total_amount.iloc[3])
        assert sample.financing_buy_value[:2].tolist() == [30.0, 5.0]
        assert sample.financing_buy_value[2:].isna().all()
        assert sample.industry_financing_buy.iloc[0] == 35.0
        assert sample.industry_margin_count.iloc[0] == 2.0
        assert sample.pe_percentile.iloc[0] == 0.75
        assert sample.pe_percentile[2:].isna().all()
        assert sample.pb_percentile.iloc[0] == pytest.approx(1 / 3)
        assert pd.isna(sample.turnover_rate.iloc[3])
        # A T record cannot replace the explicit prior-session observation.
        db.register(
            "daily_margin",
            pd.concat([financing, financing.assign(trade_date=now, financing_balance=1e6)]),
        )
        db.register(
            "daily_valuation", pd.concat([valuation, valuation.assign(trade_date=now, pb=10.0)])
        )
        pd.testing.assert_frame_equal(enrich(db, keys), sample)


def test_whitelist_and_approval():
    assert sum(map(len, FIELDS.values())) == 25
    assert all(set(FIELDS[ch]) == set(VISIBLE[ch]) for ch in FIELDS)
    assert set(FIELDS) == {"A", "B", "C", "V"}
    assert set(FIELDS["V"]) == {
        "free_float_market_cap",
        "turnover_rate",
        "pe_percentile",
        "pb_percentile",
    }
    proposal = {
        "id": "a" * 64,
        "short_id": "a" * 8,
        "fields": ["pb_percentile", "amount_60"],
        "expected_sign": 1,
    }
    ok = {"selected": [proposal]}
    assert authorize(ok, ok) == ["amount_60", "pb_percentile"]
    empty = {"selected": []}
    for a, b in ((empty, empty), (ok, empty)):
        with pytest.raises(ValueError, match="selection"):
            authorize(a, b)
    invalid = {"selected": [proposal | {"fields": ["target"]}]}
    with pytest.raises(ValueError, match="unauthorized"):
        authorize(invalid, invalid)


def test_seat_probe_fails_closed_when_vendor_ignores_year(monkeypatch, tmp_path):
    monkeypatch.setattr(source_audit, "WORK", tmp_path)
    pd.DataFrame(
        {"date": pd.to_datetime(["2019-01-02"]), "instrument_id": ["A.XSHE"]}
    ).to_parquet(tmp_path / "A.parquet")

    class Provider:
        def get_long_hu_bang(self, batch, **kw):
            assert batch == ["A.SZ"]
            assert kw["begin_date"] == 20190101 and kw["end_date"] == 20191231
            return pd.DataFrame({"TRADE_DATE": ["20200102"], "MARKET_CODE": ["A.SZ"]})

    with pytest.raises(ValueError, match="bounds"):
        source_audit.collect_disclosures(Provider())
    assert not list((tmp_path / "provider_probe").glob("*.parquet"))
