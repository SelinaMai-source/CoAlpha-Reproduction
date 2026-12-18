"""Synthetic, generic keyed-panel contracts. No service or external data."""

from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import pytest
from coalpha import cli
from coalpha.panel_mining import load_panel, event_fitness, mine_panel, destination
from coalpha.state import read, digest, write
from test_engine import ROOT, sandbox


@pytest.fixture
def panel(tmp_path):
    rng = np.random.default_rng(19)
    dates = pd.bdate_range("2023-12-15", periods=30)
    x = pd.DataFrame(
        {
            "date": np.repeat(dates, 8),
            "instrument_id": np.tile(list("abcdefgh"), len(dates)),
            "sensor": rng.normal(size=240),
            "liquidity_flag": np.tile([1] * 7 + [0], 30),
        }
    )
    x["outcome"] = x.sensor * 0.015 + 0.005 + rng.normal(size=len(x)) * 0.006
    x.loc[~x.liquidity_flag.astype(bool), "outcome"] = -1e4
    x["observed"] = x.date + pd.offsets.BDay()
    x["unused"] = 42
    data = tmp_path / "tiny.parquet"
    x.sample(frac=1, random_state=1).to_parquet(data, index=False)
    spec = tmp_path / "schema.json"
    write(
        spec,
        {
            "fields": ["sensor"],
            "target_col": "outcome",
            "tradable_col": "liquidity_flag",
            "maturity_col": "observed",
            "cost_bps": 5,
            "fitness_mode": "topk_event",
            "k": 2,
        },
    )
    return data, spec, x


def test_mask_and_cutoff_exclude_labels_only(panel):
    data, schema, x = panel
    dev = load_panel(ROOT, data, schema)
    assert len(dev.inputs) == 240 and len(dev.labels) == 7 * 29
    assert dev.labels.target.min() > -1 and dev.labels.target.iloc[0] == pytest.approx(
        x.outcome.iloc[0] - 0.0005
    )
    assert list(dev.inputs) == ["date", "instrument_id", "sensor", "scope_member"]
    assert dev.inputs.scope_member.all() and "outcome" not in str(dev.task.as_dict())
    write(
        schema,
        read(schema) | {"development_end": "2023-12-29", "fitness_mode": "cross_sectional"},
    )
    early = load_panel(ROOT, data, schema)
    assert early.inputs.date.max() <= pd.Timestamp(
        "2023-12-29"
    ) and early.labels.date.max() < pd.Timestamp("2023-12-29")
    assert (
        cli.main(
            [
                "--root",
                str(ROOT),
                "mine-panel",
                "--inputs",
                str(data),
                "--schema",
                str(schema),
                "--run-id",
                "check-only",
                "--check-only",
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "change",
    [
        {"fields": ["outcome"]},
        {"fields": ["sensor", "liquidity_flag"]},
        {"target_col": "date"},
        {"fields": ["sensor", "observed"]},
        {"fitness_mode": "bogus"},
        {"max_transport_attempts": 301},
        {"k": 0},
        {"cost_bps": -1},
        {"max_pool_corr": 1.1},
        {"seed": -1},
        {"floors": None},
        {"fields": ["sensor"] * 2},
    ],
)
def test_reject_overlap_or_bad_configuration(panel, change):
    data, schema, _ = panel
    write(schema, read(schema) | change)
    with pytest.raises(ValueError):
        load_panel(ROOT, data, schema)


def test_keys_no_maturity_fallback_and_symlink(panel, tmp_path):
    data, schema, x = panel
    s = read(schema)
    del s["maturity_col"]
    write(schema, s | {"horizon": 2})
    assert len(load_panel(ROOT, data, schema).labels) == 28 * 7
    pd.concat([x, x.iloc[:1]]).to_parquet(data, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_panel(ROOT, data, schema)
    (tmp_path / ".local").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError):
        destination(tmp_path, "run")
    with pytest.raises(ValueError):
        destination(ROOT, "../escape")


def test_known_event_discounts_and_net_returns():
    x = pd.DataFrame(
        {
            "date": np.repeat(pd.to_datetime(["2020-01-06", "2021-01-06"]), 4),
            "instrument_id": list("abcd") * 2,
            "value": [1.0, 3.0, 2.0, 4.0] * 2,
        }
    )
    y = x[["date", "instrument_id"]].assign(
        target=[0.01, 0.02, 0.03, 0.04, -0.09, -0.08, -0.07, -0.06]
    )
    result = event_fitness(x, y, 2)
    s = result["score"]
    assert s["rank_ic"] == pytest.approx(0.8)
    assert s["topk_net_return"] == pytest.approx(-0.02)
    assert s["annual_sign_rate"] == 0.5
    assert s["ndcg_at_k"] == pytest.approx(
        (0.03 + 0.01 / np.log2(3)) / (0.03 + 0.02 / np.log2(3))
    )


class PanelMock:
    config = SimpleNamespace(
        model="fixture", generation_max_tokens=4096, generation_batch_size=3, endpoint="offline"
    )

    def __init__(self):
        self.ledger = self
        self.seen = []

    def summary(self):
        return {"requests": len(self.seen)}

    def blocking_requests(self):
        return {}

    def chat(self, system, body, identity, **kwargs):
        self.seen.append(body)
        assert "liquidity_flag" not in body and "outcome" not in body and "unused" not in body
        text = "Test guidance"
        if kwargs["json_mode"]:
            result = json.loads(body.splitlines()[-1])["required_response"]
            for item in result.get("factors", []):
                item.update(fields=["sensor"], code="def factor(df):\n    return df.sensor")
            for item in result.get("reviews", []):
                item.update(verdict="PASS", reason="fixture")
            text = json.dumps(result)
        key = digest(identity)
        return {"text": text, "complete": True}, {
            "model": "fixture",
            "request_hash": key,
            "response_id": key,
        }


def test_mine_panel_export_real_worker(panel, tmp_path):
    data, schema, x = panel
    worker = sandbox()
    (tmp_path / "configs").mkdir()
    write(tmp_path / "configs/profiles.json", read(ROOT / "configs/profiles.json"))
    client = PanelMock()
    answer = mine_panel(
        tmp_path, data, schema, "demo", client=client, sandbox=worker, export_values=True
    )
    out = destination(tmp_path, "demo")
    assert answer["status"] == "COMPLETE" and answer["value_files"] == 1
    root = read(out / "frozen.json")[0]
    assert root["score"]["ndcg_at_k"] > 0.5
    path = out / "values" / (root["factor_id"] + ".parquet")
    assert path.stat().st_mode & 0o222 == 0
    result = pd.read_parquet(path)
    assert list(result) == ["date", "instrument_id", "value"] and len(result) == len(x)
    np.testing.assert_allclose(result.value, x.sensor)
    assert root["review_status"] == "REVIEW_PASSED" and root["event_days"] == 29
