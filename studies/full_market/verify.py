"""Audit the public evidence offline without executing any proposed source."""

import hashlib

import numpy as np
import pandas as pd
from coalpha.contracts import definition_hash, source_hash
from coalpha.factor import Factor
from coalpha.state import canonical, digest, file_hash, read

from .freeze import LAYERS, OUT, screen
from .mine import PLAN, TASK, UNITS


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(path=OUT):
    locked = read(path / "frozen.json")
    replay = read(path / "replay.json")
    signed = locked["factors"]
    checks = read(path.parent / "semantics.json")
    require(
        locked["frozen"]
        and locked["protocol_hash"] == digest(PLAN)
        and locked["development_sha256"] == locked["inputs"]["sha256"],
        "Input freeze",
    )
    require(replay["freeze_sha256"] == file_hash(path / "frozen.json"), "Replay freeze")
    fingerprint = replay.pop("manifest_sha256")
    require(replay.pop("overlap_exact"), "Unequal development values")
    require(
        hashlib.sha256((canonical(replay) + "\n").encode()).hexdigest() == fingerprint,
        "Manifest checksum",
    )
    ids = [f["id"] for f in signed]
    require(
        len(set(ids)) == len(ids) == locked["counts"]["frozen"] == len(replay["files"]),
        "Factor count",
    )
    counts = locked["counts"]
    require(set(counts["attempted_layers"]) == set(LAYERS.values()), "Missing agent levels")
    require(
        replay["candidate_attempts"] == counts["candidate_attempts"]
        and 0
        < replay["transport_attempts"]
        == locked["usage"]["attempts"]
        <= PLAN["max_transport_attempts"],
        "Attempt count",
    )
    reg = pd.read_csv(path / "attempts.csv")
    require(
        set(reg.loc[reg.decision == "FROZEN", "factor_id"]) == set(ids), "Selection registry"
    )
    for row, artifact in zip(signed, replay["files"], strict=True):
        key = row["id"]
        parent = row["lineage"]
        spec = Factor.from_dict(row["definition"])
        spec.validate(set(UNITS))
        require(
            key == digest(parent["trial"])
            and parent["task_hash"] == TASK.hash
            and row["layer"] == LAYERS[row["agent"]],
            "Trial binding",
        )
        require(
            parent["source_hash"] == source_hash(spec.code)
            and parent["definition_hash"] == definition_hash(spec.registered())
            and spec.ast_hash == row["definition"]["ast_hash"],
            "Formula binding",
        )
        require(
            [r["role"] for r in row["reviews"]] == ["code_quality_agent", "judge_agent"]
            and all(
                r["verdict"] == "PASS" and r["source_hash"] == parent["source_hash"]
                for r in row["reviews"]
            ),
            "Model reviews",
        )
        require(
            checks[key] == row["independent_review"] and checks[key]["verdict"] == "PASS",
            "Independent review",
        )
        m = row["metrics"]
        require(
            screen(m) == "PASS"
            and np.sign(m["train"]["target_5"]["rank_ic"]) == m["direction"]
            and row["train_score"] >= PLAN["min_percentile"],
            "Score or orientation",
        )
        require(
            artifact["id"] == key[:16]
            and artifact["verified_overlap"] == m["rows"] == locked["inputs"]["rows"]
            and artifact["last"] == "2026-07-24",
            "Replay coverage",
        )
    corr = pd.read_csv(path / "correlations.csv", index_col=0)
    require(list(corr.index) == ids == list(corr.columns), "Correlation labels")
    a = corr.to_numpy()
    require(
        np.isfinite(a).all()
        and np.allclose(a, a.T)
        and np.allclose(a.diagonal(), 1)
        and (abs(a - np.eye(len(ids))) < PLAN["max_pool_corr"]).all(),
        "Redundant or unverified factors",
    )
    return len(ids)


if __name__ == "__main__":
    print(verify(), "definitions and receipts verified")
