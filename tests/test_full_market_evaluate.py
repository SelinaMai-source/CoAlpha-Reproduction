"""Synthetic clocks, real isolated execution and independent metric checks."""

import json

import numpy as np
import pandas as pd
import pytest
from coalpha.contracts import definition_hash, source_hash
from coalpha.factor import Factor
from coalpha.fitness import metrics
from coalpha.state import digest, file_hash
from studies.full_market import evaluate as ev


def proposal(fields=("close",), **kwargs):
    params = {"dependency": "finite", "stock_scope": "instrument", **kwargs}
    spec = Factor(
        'def factor(df):\n    return df["close"].diff(1).rename("factor")',
        "Synthetic change test",
        fields,
        2,
        **params,
    )
    trial = ["unit", 0]
    registered = spec.registered()
    return {
        **registered,
        "trial": trial,
        "factor_id": digest(trial),
        "candidate_id": digest(trial),
        "definition_hash": definition_hash(registered),
        "source_hash": source_hash(spec.code),
        "status": "EVALUATED",
        "review_status": "REVIEW_PASSED",
        "local_validation": {"rows": 20},
    }


def panel():
    days = pd.bdate_range("2021-11-01", periods=21).append(
        pd.bdate_range("2022-01-03", periods=20)
    )
    x = pd.DataFrame({"date": days.repeat(5), "instrument_id": list("abcde") * len(days)})
    t = np.arange(len(x)) // 5
    signal = np.tile(np.arange(5), len(days))
    x["close"] = 50.0 + t * signal
    x["tradable"] = x.instrument_id.ne("e")
    x["target_5"] = np.where(x.date.dt.year.eq(2021), -signal, signal).astype(float)
    x["target_10"] = -x["target_5"]
    x.loc[x.instrument_id.eq("e"), "target_5"] = -9999.0
    return x


def test_real_sandbox_keeps_raw_sign_and_unlabelled_replay(tmp_path):
    x = panel()
    inp = tmp_path / "inputs.parquet"
    replay = tmp_path / "replay.parquet"
    x.sample(frac=1, random_state=45).to_parquet(inp, index=False)
    x[ev.KEYS + ["close"]].to_parquet(replay, index=False)
    row = proposal()
    report = ev.run(inp, row, tmp_path / "scored")
    out = tmp_path / "scored" / (row["factor_id"] + ".parquet")
    assert report["direction"] == -1 and report["primary"] == "target_5"
    assert report["sha256"] == file_hash(out) and not (out.stat().st_mode & 0o222)
    assert report["train"]["target_5"]["rank_ic"] == pytest.approx(-1)
    assert report["validation"]["target_5"]["rank_ic"] == pytest.approx(1)
    assert report["validation"]["target_10"]["rank_ic"] == pytest.approx(-1)
    assert report["train"]["target_5"]["valid_dates"] == 14
    assert report["validation"]["target_10"]["valid_dates"] == 9
    assert report["train"]["target_5"]["boundary_targets_excluded"] == 24
    assert report["train"]["target_10"]["boundary_targets_excluded"] == 44
    assert report["train"]["target_5"]["coverage"] == pytest.approx(14 / 15)
    raw = pd.read_parquet(out)
    expected = x[ev.KEYS].assign(value=x.groupby("instrument_id").close.diff())
    pd.testing.assert_frame_equal(raw, expected)
    # The history starts in training and does not restart at the validation boundary.
    assert raw.loc[raw.date.eq(pd.Timestamp("2022-01-03")), "value"].notna().all()
    result = ev.run(replay, row, tmp_path / "replayed", replay=True)
    assert result["replay"] and not {"validation", "train", "direction"}.intersection(result)
    assert result["sha256"] == report["sha256"]
    json.dumps([report, result], allow_nan=False)


def test_statistics_match_reference_with_ties_gaps_constants_and_untradable_rows():
    x = panel()
    rng = np.random.default_rng(2)
    x["value"] = rng.integers(0, 5, len(x)).astype(float)
    x["target_5"] = rng.normal(size=len(x))
    x.loc[:4, "value"] = 2.0
    x.loc[5:6, "target_5"] = np.nan
    x.loc[10, "value"] = np.nan
    x.loc[15:19, "target_5"] = 4.0
    mask = x.tradable.to_numpy()
    result = ev._scores(x, mask, {c: x[c].to_numpy() for c in ev.TARGETS})
    for year, period in [(2021, "train"), (2022, "validation")]:
        for h in ev.HORIZONS:
            field = f"target_{h}"
            block = x[x.date.dt.year.eq(year)]
            cutoff = block.date.unique()[-(h + 1)]
            eligible = block.loc[(block.date < cutoff) & block.tradable & block[field].notna()]
            ref = metrics(eligible.rename(columns={field: "target"}))
            actual = result[period][field]
            for key in ["ic", "rank_ic", "icir", "rank_icir", "valid_dates"]:
                assert actual[key] == pytest.approx(ref[key], abs=1e-12)
            assert actual["coverage"] == pytest.approx(eligible.value.notna().mean())
    before = result["train"]
    x.loc[x.date.dt.year.eq(2022), "target_5"] *= -2
    after = ev._scores(x, mask, {c: x[c].to_numpy() for c in ev.TARGETS})
    assert after["train"] == before and after["direction"] == result["direction"]


def test_no_valid_training_observations_do_not_infer_validation_direction():
    x = panel()
    x["value"] = x.close
    x.loc[x.date.dt.year.eq(2021), "target_5"] = np.nan
    result = ev._scores(x, x.tradable.to_numpy(), {c: x[c].to_numpy() for c in ev.TARGETS})
    assert result["direction"] is None
    assert result["train"]["target_5"]["rank_icir"] is None
    assert result["train"]["target_5"]["coverage"] is None
    assert result["validation"]["target_5"]["rank_ic"] == pytest.approx(1.0)
    json.dumps(result, allow_nan=False)


def test_chunks_keep_complete_histories_and_hide_all_targets(tmp_path, monkeypatch):
    x = panel()
    x["unused"] = 100.0
    file = tmp_path / "panel.parquet"
    x.to_parquet(file, index=False)
    calls = []

    class Checked:
        def __init__(self, *args, **kwargs):
            pass

        def probe(self):
            calls.append("probe")

        def _run_ordered(self, spec, data, keys, scoped, function):
            assert list(data) == [*ev.KEYS, "close", ev.MEMBER_SCOPE]
            assert scoped and data[ev.MEMBER_SCOPE].all() and function == "factor"
            assert data.groupby("instrument_id").size().eq(41).all()
            calls.append(len(data))
            return data[keys].assign(value=data.groupby("instrument_id").close.diff())

    monkeypatch.setattr(ev, "Sandbox", Checked)
    monkeypatch.setattr(ev, "BLOCK_ROWS", 82)
    result = ev.run(file, proposal(), tmp_path / "out")
    assert calls == ["probe", 82, 82, 41]
    saved = pd.read_parquet(tmp_path / "out" / (result["factor_id"] + ".parquet"))
    pd.testing.assert_series_equal(
        saved.value, x.groupby("instrument_id").close.diff(), check_names=False
    )


@pytest.mark.parametrize(
    "update",
    [
        {"status": "REJECTED"},
        {"review_status": "LOCAL_ONLY"},
        {"local_validation": None},
        {"factor_id": "../outside"},
        {"trial": ["other", 0]},
        {"source_hash": "0" * 64},
        {"ast_hash": "0" * 64},
        {"definition_hash": "0" * 64},
        {"candidate_id": "0" * 64},
        {"stock_scope": "member_panel"},
        {"dependency": "recursive"},
        {"clock": "open"},
        {"fields": ["target_5"]},
        {"fields": ["tradable"]},
        {"fields": ["close", "close"]},
    ],
)
def test_unreviewed_or_altered_rows_fail_before_io(tmp_path, update):
    with pytest.raises(ValueError):
        ev.run(tmp_path / "absent", proposal() | update, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_physical_boundaries_and_keys(tmp_path):
    src = tmp_path / "test.parquet"
    x = panel()
    x.to_parquet(src, index=False)
    with pytest.raises(ValueError, match="features only"):
        ev._project(src, ["close"], True)
    pd.concat([x, x.iloc[:1]]).to_parquet(src, index=False)
    with pytest.raises(ValueError, match="Duplicate panel"):
        ev._project(src, ["close"], False)
    x.assign(tradable=x.tradable.astype(int)).to_parquet(src, index=False)
    with pytest.raises(ValueError, match="boolean"):
        ev._project(src, ["close"], False)
    x.loc[0, "date"] = pd.Timestamp("2015-12-31")
    x.to_parquet(src, index=False)
    with pytest.raises(ValueError, match="physically confined"):
        ev._project(src, ["close"], False)


def test_repeat_export_never_replaces_an_existing_delivery(tmp_path):
    frame = panel()[ev.KEYS].assign(value=1.0)
    key = digest(["sample"])
    receipt = ev._publish(frame, tmp_path, key)
    assert receipt == ev._publish(frame, tmp_path, key)
    with pytest.raises(ValueError, match="Conflicting"):
        ev._publish(frame.assign(value=2.0), tmp_path, key)
    assert receipt == file_hash(tmp_path / (key + ".parquet"))


def test_constant_daily_correlations_have_no_information_ratio():
    assert ev._ratio(np.full(1450, 0.13)) is None
