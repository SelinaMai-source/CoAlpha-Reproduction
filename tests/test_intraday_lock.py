"""Check the freeze boundary using synthetic observations and receipts only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from studies.intraday import evaluate as ev


def _trial(layer, agent, slot, depth=0, status="MISSING_PROPOSAL"):
    trial = ["initial", layer, agent, slot] + ["repair", 1] * depth
    return {
        "trial": trial,
        "factor_id": ev.digest(trial),
        "agent": agent,
        "parents": [ev.digest(trial[:-2])] if depth else [],
        "status": status,
    }


def _path(row):
    return Path("agents") / row["agent"] / "trials" / (row["factor_id"] + ".json")


def _slots():
    return [
        _trial(layer, agent, n)
        for layer, agent in ev.PLAN["agents"]
        for n in range(ev.PLAN["candidates_per_agent"])
    ]


def _check(rows):
    return ev.complete_slots(list(map(_path, rows)), rows)


def test_slots_require_exact_coverage_and_repair_lineage():
    rows = _slots()
    assert _check(rows) == 28
    layer, agent = ev.PLAN["agents"][0]
    for invalid in [
        rows[1:],
        rows + [rows[0]],
        [_trial(layer, agent, True), *rows[1:]],
        [_trial(layer, agent, "parse"), *rows[1:]],
        [_trial(layer, agent, 2), *rows[1:]],
        [_trial("unknown", agent, 0), *rows[1:]],
        [_trial(layer, "other", 0), *rows[1:]],
        [_trial(layer, agent, 0, 1), *rows[1:]],
        [_trial(layer, agent, 0, status="REPAIR_PARENT"), *rows[1:]],
        [_trial(layer, agent, 0, status="UNVERIFIED"), *rows[1:]],
        rows + [_trial(layer, agent, 0, 1, status="REJECTED")],
    ]:
        with pytest.raises(ValueError):
            _check(invalid)
    rows[0]["status"] = "REPAIR_PARENT"
    rows.append(_trial(layer, agent, 0, 1, status="REPAIR_PARENT"))
    rows.append(_trial(layer, agent, 0, 2, status="REJECTED"))
    assert _check(rows[::-1]) == 28
    with pytest.raises(ValueError, match="Missing repair parent"):
        _check([*rows[:-1], rows[-1] | {"parents": []}])
    with pytest.raises(ValueError):
        _check([*rows[:-2], rows[-1]])
    with pytest.raises(ValueError):
        _check([*rows, _trial(layer, agent, 0, 3, status="REJECTED")])


def _audit(path, frame):
    path.parent.mkdir(exist_ok=True, parents=True)
    frame.to_parquet(path, index=False)
    item = {
        "first": str(frame.date.min().date()),
        "last": str(frame.date.max().date()),
        "rows": len(frame),
        "sha256": ev.file_hash(path),
        "features": list(ev.UNITS),
    }
    if "tradable" in frame:
        item["tradable"] = int(frame.tradable.sum())
    ev.write(path.with_suffix(".audit.json"), item)


def _values(_, frame):
    return frame[ev.KEYS].assign(value=frame.am_ret)


@pytest.fixture
def study(tmp_path, monkeypatch):
    for name, value in {
        "PANEL": tmp_path / "development.parquet",
        "WORK": tmp_path,
        "EVIDENCE": tmp_path / "public",
        "HERE": tmp_path,
        "calculate": _values,
        "accounting": lambda: {"transport_attempts": 0},
    }.items():
        monkeypatch.setattr(ev, name, value)
    dates = pd.to_datetime(["2021-01-04", "2022-02-02", "2023-01-10", "2026-07-24"])
    frame = pd.DataFrame(
        {
            "date": dates.repeat(6),
            "instrument_id": list("abcdef") * 4,
            **{k: 1.0 for k in ev.UNITS},
        }
    )
    frame["am_ret"] = np.tile(np.arange(6) / 100, 4)
    dev = frame.iloc[:18].copy()
    dev["target"] = -dev.am_ret
    dev["tradable"] = True
    _audit(ev.PANEL, dev)
    _audit(ev.WORK / "replay.parquet", frame)
    ev.write(ev.HERE / "protocol.json", ev.PLAN)
    ev.write(
        ev.WORK / "identity.json",
        {
            "plan": ev.digest(ev.PLAN),
            "model": ev.MODEL,
            "scope": ev.SCOPE,
            "panel": ev.file_hash(ev.PANEL),
        },
    )
    rows = _slots()
    row = rows[0]
    spec = ev.Factor(
        'def factor(df):\n    """Morning change."""\n    return df["am_ret"].rename("factor")\n',
        "Morning performance could reverse.",
        ("am_ret",),
        1,
        dependency="finite",
        stock_scope="instrument",
    )
    row.update(spec.registered())
    row.update(
        status="EVALUATED",
        model=ev.MODEL,
        task_hash=ev.TASK.hash,
        candidate_id=row["factor_id"],
        source_hash=ev.source_hash(spec.code),
        definition_hash=ev.definition_hash(spec.registered()),
        review_status="REVIEW_PASSED",
        local_validation={},
    )
    for role in ["code_quality_agent", "judge_agent"]:
        path = (
            ev.WORK
            / _path(row).parents[1]
            / "reviews"
            / (ev.digest(row["trial"] + [role]) + ".json")
        )
        ev.write(path, {**row, "role": role, "verdict": "PASS", "semantics_match": True})
    ev.write(ev.WORK / _path(row), row)
    ev.score(preview=True)
    with pytest.raises(ValueError, match="unfinished"):
        ev.score(preview=False)
    for r in rows[1:]:
        ev.write(ev.WORK / _path(r), r)
    monkeypatch.setattr(ev, "calculate", lambda *_: pytest.fail("Preview should be reused"))
    ev.score(preview=False)
    monkeypatch.setattr(ev, "calculate", _values)
    return row, dev, frame


def test_exact_prefix_and_train_orientation(study):
    row, dev, frame = study
    lock, library, scores = ev.frozen_library()
    assert lock["slots"] == 28 and lock["selected"] == [row["factor_id"]]
    assert len(library) == 1 and library[0]["direction"] == -1
    assert len(ev.recorded_prefix(row, scores[row["factor_id"]], dev)) == len(dev)
    destination = ev.WORK / "result"
    try:
        ev.export(destination)
        assert destination.stat().st_mode & 0o777 == 0o500
        assert all(p.stat().st_mode & 0o777 == 0o444 for p in destination.iterdir())
        manifest = ev.read(destination / "manifest.json")
        values = pd.read_parquet(destination / manifest["files"][0]["file"])
        assert len(values) == len(frame)
        np.testing.assert_array_equal(values.value, -frame.am_ret)
        assert list(values) == [*ev.KEYS, "value"]
        assert ev.read(ev.EVIDENCE / "replay.json")["exact_prefix"] is True
    finally:
        if destination.exists():
            destination.chmod(0o700)


def test_replay_and_raw_must_match_frozen_evidence(study):
    row, dev, frame = study
    _, _, scores = ev.frozen_library()
    score = scores[row["factor_id"]]
    raw = ev.WORK / "raw" / (row["factor_id"] + ".parquet")
    values = pd.read_parquet(raw)
    values.iloc[:-1].to_parquet(raw, index=False)
    with pytest.raises(ValueError, match="raw observations"):
        ev.export(ev.WORK / "unused")
    with pytest.raises(ValueError, match="Incomplete raw"):
        ev.recorded_prefix(row, score | {"raw_hash": ev.file_hash(raw)}, dev)
    values.iloc[::-1].to_parquet(raw, index=False)
    with pytest.raises(ValueError, match="Incomplete raw"):
        ev.recorded_prefix(row, score | {"raw_hash": ev.file_hash(raw)}, dev)
    frame.loc[frame.index[-1], "am_ret"] += 0.001
    frame.to_parquet(ev.WORK / "replay.parquet", index=False)
    with pytest.raises(ValueError, match="Panel audit"):
        ev.export(ev.WORK / "unused")


def test_direction_and_plan_cannot_be_substituted(study):
    path = ev.EVIDENCE / "library.json"
    library = ev.read(path)
    library[0]["direction"] = 1
    ev.write(path, library)
    lock_path = ev.EVIDENCE / "lock.json"
    ev.write(lock_path, ev.read(lock_path) | {"definitions": ev.digest(library)})
    with pytest.raises(ValueError, match="direction"):
        ev.frozen_library()
    ev.write(ev.HERE / "protocol.json", ev.PLAN | {"max_pool_corr": 0.99})
    with pytest.raises(ValueError, match="registered design"):
        ev.frozen_library()
