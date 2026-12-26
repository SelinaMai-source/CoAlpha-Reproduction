"""Offline training checks, one-time validation, causal replay and a read-only handoff."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from coalpha.micro_panel import require
from coalpha.parallel_checks import PanelSandbox
from coalpha.state import digest, file_hash, freeze, lock, read
from studies.intraday_v2.mine import check_boundary, check_inputs

from .audit import audit, reviewed
from .evolve import registration, train_labels
from .metrics import (
    EVIDENCE,
    correlations,
    gate,
    orthogonal,
    prepare,
    split_stats,
    training_order,
)
from .mine import JOBS, PLAN, contract, panel
from .panel import FIELDS, KEYS, ROOT, WORK


def summary(row, spec):
    return {
        "id": row["factor_id"],
        "short_id": row["factor_id"][:8],
        "channel": row["trial"][1],
        "definition_hash": row["definition_hash"],
        "model": row["model"],
        "source_hash": row["source_hash"],
        "fields": list(spec.fields),
        "expected_sign": spec.expected_sign,
        "oriented": True,
        "orientation": "expected_sign_applied_once",
        "origin": "new_head_search",
    }


def preview():
    """Report training only. Neither successful reviews nor a pause unlock validation."""
    registration()
    records = []
    for model in JOBS:
        for row, spec in reviewed(model):
            channel = row["trial"][1]
            frame = panel(channel, training=True)
            base = train_labels(channel, frame)
            out, temporal = PanelSandbox(ROOT).validate_values(spec, frame, enforce_window=True)
            stats = split_stats(base, out, spec.expected_sign, splits=("train",))
            records.append(summary(row, spec) | stats | {"sandbox": temporal})
    return {"accounting": audit(), "training": records}


def replay(row, spec, data):
    channel = row["trial"][1]
    check_inputs(spec, units=FIELDS[channel])
    frame = data[KEYS + list(FIELDS[channel])].assign(scope_member=True)
    worker = PanelSandbox(ROOT)
    out, temporal = worker.validate_values(spec, frame, enforce_window=True)
    train = data.date.between(*PLAN["train"]) & data.tradable
    prefix = worker.compute(spec, frame.loc[train].reset_index(drop=True))
    pd.testing.assert_frame_equal(
        prefix, out.loc[train].reset_index(drop=True), check_exact=True
    )
    info = summary(row, spec) | split_stats(data, out, spec.expected_sign)
    info.update(sandbox=temporal, rows=len(out), prefix_rows=len(prefix))
    info["status"] = gate(info)
    return info, out.assign(value=out.value * spec.expected_sign)


def check_values(path, row):
    check_boundary(path)
    values = pd.read_parquet(path)
    require(
        values.columns.tolist() == KEYS + ["value"]
        and len(values) == row["rows"]
        and not values.duplicated(KEYS).any()
        and not values[KEYS].isna().any().any()
        and row["oriented"] is True
        and row["expected_sign"] in (-1, 1)
        and row["short_id"] == row["id"][:8]
        and path.name == row["short_id"] + ".parquet"
        and row["file"] == path.name
        and file_hash(path) == row["sha256"],
        "Invalid three-column export",
    )


def output_meta(row, values):
    path = WORK / "values" / (row["short_id"] + ".parquet")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        values.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), values, check_exact=True)
    path.chmod(0o400)
    return row | {"file": path.name, "sha256": file_hash(path)}


def freeze_results():
    registration()
    require(digest(contract()) == digest(read(WORK / "protocol.json")), "Changed protocol")
    receipts = audit()
    proposals = [(row, spec) for model in JOBS for row, spec in reviewed(model)]
    exclusions = read(EVIDENCE / "exclusions.json")
    require(
        set(exclusions) <= {row["definition_hash"] for row, _ in proposals},
        "Unknown semantic veto",
    )
    # Final validation cannot admit new identities on a restart.
    seal = {
        "accounting": receipts,
        "definitions": [row["definition_hash"] for row, _ in proposals],
        "exclusions": exclusions,
        "protocol": digest(contract()),
    }
    freeze(WORK / "validation_seal.json", seal)
    base, train, refs, historical = prepare()
    require(
        digest(read(WORK / "reference_hashes.json"))
        == read(WORK / "registration.json")["prior_values"],
        "Historical reference pool changed",
    )
    history, prior, _, vec = historical
    selected = []
    require(history["orthogonal"], "Historical comparator violates the pool threshold")
    meta = prior | {
        "origin": "historical_reassessment",
        "new_universe": history["new_universe"],
        "new_universe_gate": history["new_universe_gate"],
        "pool_correlations": history["pool_correlations"],
    }
    selected.append(meta)
    refs[prior["id"]] = vec
    panels = {"A": base, "B": panel("B", training=False)}
    columns = KEYS + ["target", "tradable", "matured_on"]
    pd.testing.assert_frame_equal(base[columns], panels["B"][columns], check_exact=True)
    records, scores = [], {}
    for row, spec in proposals:
        info, oriented = replay(row, spec, panels[row["trial"][1]])
        if info["definition_hash"] in exclusions:
            info.update(
                status="SEMANTIC_EXCLUSION", exclusion=exclusions[info["definition_hash"]]
            )
        records.append(info)
        scores[info["id"]] = oriented
    ranked = training_order(
        [r for r in records if r["train"].get("head_pair_accuracy") is not None]
    )
    for info in ranked:
        key = info["id"]
        vec = scores[key].set_index(KEYS).value.reindex(train)
        corr = correlations(vec, refs)
        info["pool_correlations"] = corr
        if info["status"] != "PASS":
            continue
        if not orthogonal(corr):
            info["status"] = "CORRELATION"
        elif len(selected) >= PLAN["limit"]:
            info["status"] = "POOL_CAP"
        else:
            info["status"] = "ADMITTED"
            refs[key] = vec
            selected.append(output_meta(info, scores[key]))
    frozen = {
        "seal": seal,
        "historical": history,
        "records": records,
        "factors": selected,
        "parent_selection": {
            m: read(WORK / m / "parents.json")
            for m in JOBS
            if (WORK / m / "parents.json").exists()
        },
    }
    freeze(WORK / "frozen.json", frozen)
    return frozen


def publish(target, rows):
    """Stage all files privately and publish only a complete, immutable directory."""
    require(
        target.is_absolute()
        and not target.exists()
        and not target.is_symlink()
        and not target.resolve().is_relative_to(ROOT),
        "Expected a new external export directory",
    )
    require(
        0 < len(rows) <= PLAN["limit"] and len({r["short_id"] for r in rows}) == len(rows),
        "Invalid handoff count",
    )
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir(mode=0o700)
        for row in rows:
            name = row["file"]
            require(Path(name).name == name, "Invalid file name")
            folder = (
                ROOT / ".local/review_6d"
                if row["origin"] == "historical_reassessment"
                else WORK / "values"
            )
            source = folder / name
            require(not source.is_symlink(), "Expected a regular source file")
            check_values(source, row)
            path = stage / name
            shutil.copyfile(source, path)
            check_values(path, row)
            path.chmod(0o444)
        manifest = stage / "manifest.json"
        freeze(manifest, {"columns": KEYS + ["value"], "factors": rows})
        manifest.chmod(0o444)
        require(not target.exists() and not target.is_symlink(), "Destination changed")
        os.rename(stage, target)
        target.chmod(0o555)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preview", "freeze", "export"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with lock(WORK / "run.lock"):
        if args.mode == "preview":
            print(preview())
        elif args.mode == "freeze":
            result = freeze_results()
            print("Frozen", [r["short_id"] for r in result["factors"]])
        else:
            require(args.output is not None, "A new destination is required")
            publish(args.output, read(WORK / "frozen.json")["factors"])
