"""Recompute only a frozen library on unlabelled prices. Export with no code or strategy metadata."""

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from coalpha.state import digest, file_hash, freeze, read, write

from .evaluate import run
from .freeze import OUT, SIGNED_OUT, screen
from .mine import PANEL, PLAN, SIGNED_PLAN, SIGNED_WORK, WORK
from .score import checked_trial

KEYS = ["date", "instrument_id"]
COLUMNS = KEYS + ["value"]


def identical(a, b):
    if list(a) != COLUMNS or list(b) != COLUMNS or len(a) != len(b):
        raise ValueError("The replay and development slices differ in shape")
    if not a[KEYS].reset_index(drop=True).equals(b[KEYS].reset_index(drop=True)):
        raise ValueError("Different development keys")
    if not np.array_equal(a.value.to_numpy(), b.value.to_numpy(), equal_nan=True):
        raise ValueError("Different development values")


def replay(factor, stage):
    key = factor["id"]
    ident = key[:16]
    trial = checked_trial(WORK / "agents" / factor["agent"] / "trials" / (key + ".json"))
    if (
        trial["source_hash"] != factor["lineage"]["source_hash"]
        or trial["definition_hash"] != factor["lineage"]["definition_hash"]
    ):
        raise ValueError("Frozen definition changed")
    if PLAN.get("enforce_expected_sign") or "expected_sign" in trial:
        expected = trial.get("expected_sign")
        if (
            type(expected) is not int
            or expected != factor["definition"].get("expected_sign")
            or expected != factor["metrics"].get("expected_sign")
            or screen(factor["metrics"], enforce_expected_sign=True) != "PASS"
        ):
            raise ValueError("Unverified training declaration")
    raw = WORK / "raw" / (key + ".parquet")
    if file_hash(raw) != factor["metrics"]["sha256"]:
        raise ValueError("Development vector changed")
    full = WORK / "recomputed" / raw.name
    receipt = WORK / "recomputed" / (key + ".json")
    if not receipt.exists():
        audit = run(PANEL.with_name("replay.parquet"), trial, full.parent, replay=True)
        freeze(receipt, audit)
    if file_hash(full) != read(receipt)["sha256"]:
        raise ValueError("Replay hash mismatch")
    start = pd.Timestamp("2018-01-01")
    end = pd.Timestamp("2026-07-24")
    data = pq.read_table(full, columns=COLUMNS, use_threads=False).to_pandas(use_threads=False)
    before = data.loc[data.date.lt(pd.Timestamp("2024-01-01"))]
    ref = pd.read_parquet(raw, columns=COLUMNS)
    identical(ref, before)
    n = len(ref)
    del before, ref
    data = data.loc[data.date.ge(start)].copy()
    if data.empty or data.date.max() != end or data.duplicated(KEYS).any():
        raise ValueError("Replay key or end date mismatch")
    direction = factor["metrics"]["direction"]
    if direction not in (-1, 1):
        raise ValueError("Unverified training orientation")
    data["value"] *= direction
    if np.isinf(data.value).any():
        raise ValueError("Infinite export")
    path = stage / (ident + ".parquet")
    data.to_parquet(path, index=False, compression="zstd", row_group_size=131072)
    path.chmod(0o444)
    return {
        "id": ident,
        "file": path.name,
        "sha256": file_hash(path),
        "rows": len(data),
        "first": str(data.date.min().date()),
        "last": str(data.date.max().date()),
        "verified_overlap": n,
        "finite": int(data.value.notna().sum()),
    }


def export(dest):
    os.umask(0o077)
    doc = read(OUT / "frozen.json")
    if not (
        doc["frozen"]
        and doc["development_sha256"] == file_hash(PANEL)
        and digest(PLAN) == doc["protocol_hash"]
        and doc["factors"]
    ):
        raise ValueError("Invalid freeze receipt")
    if (
        file_hash(PANEL.with_name("replay.parquet"))
        != read(PANEL.with_name("replay_audit.json"))["sha256"]
    ):
        raise ValueError("Unverified market replay")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new destination")
    if len({x["id"][:16] for x in doc["factors"]}) != len(doc["factors"]):
        raise ValueError("Short identifier collision")
    with tempfile.TemporaryDirectory(dir=dest.parent) as private:
        stage = Path(private) / "signed"
        stage.mkdir(mode=0o700)
        with ThreadPoolExecutor(6) as pool:
            records = list(pool.map(lambda x: replay(x, stage), doc["factors"]))
        manifest = {
            "version": 1,
            "columns": COLUMNS,
            "orientation": "positive training IC rank",
            "origin": "daily_close",
            "train_end": "2021-12-31",
            "validation_end": "2023-12-31",
            "transport_attempts": doc["usage"]["attempts"],
            "candidate_attempts": doc["counts"]["candidate_attempts"],
            "freeze_sha256": file_hash(OUT / "frozen.json"),
            "files": records,
        }
        receipt = stage / "manifest.json"
        write(receipt, manifest)
        receipt.chmod(0o444)
        evidence = dict(manifest_sha256=file_hash(receipt), overlap_exact=True, **manifest)
        freeze(OUT / "replay.json", evidence)
        # Moving a subdirectory between parents updates its dot-dot entry.
        # Keep owner-only access until the atomic move has completed.
        stage.rename(dest)
        dest.chmod(0o500)
    print("Verified and published", len(records), evidence["manifest_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--legacy", action="store_true", help="Replay the unsigned archive")
    args = cli.parse_args()
    if not args.legacy and (
        (SIGNED_WORK / "identity.json").exists() or (SIGNED_OUT / "frozen.json").exists()
    ):
        PLAN, WORK, OUT = SIGNED_PLAN, SIGNED_WORK, SIGNED_OUT
    export(args.output)
