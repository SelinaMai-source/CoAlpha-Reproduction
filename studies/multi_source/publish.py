"""After sign-off, reproduce scores without returns and publish only oriented values."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from coalpha.contracts import definition_hash
from coalpha.factor import Factor
from coalpha.micro_panel import require
from coalpha.state import digest, file_hash, freeze, read

from .mine import END, EVIDENCE, KEYS, ROOT, START, WORK, run_sandbox

TARGET = Path("/tmp/coalpha_multisource_readonly")
COLUMNS = [*KEYS, "value"]
LAST = "2026-07-24"


def load_inputs(selected):
    from .replay_panel import REPLAY_PATH

    meta = read(REPLAY_PATH.with_name("replay_manifest.json"))
    require(meta["sha256"] == file_hash(REPLAY_PATH), "Changed input file")
    require(meta["selected"] == [item["id"] for item in selected], "Unexpected replay cohort")
    data = pd.read_parquet(REPLAY_PATH)
    names = set().union(*(set(item["fields"]) for item in selected))
    require(set(data) == names.union(KEYS) and len(data) == meta["rows"], "Extra fields")
    require(
        not data.duplicated(KEYS).any() and not data[KEYS].isna().any().any(),
        "Invalid instrument keys",
    )
    require(
        data.date.between(START, LAST).all() and data.date.max() == pd.Timestamp(LAST),
        "Invalid replay span",
    )
    return data.sort_values(KEYS, ignore_index=True)


def same_prefix(values, prefix):
    subset = values[values.date.le(END)].reset_index(drop=True)
    pd.testing.assert_frame_equal(subset, prefix, check_exact=True)
    actual = subset.value.to_numpy(dtype="float64").view("uint64")
    previous = prefix.value.to_numpy(dtype="float64").view("uint64")
    require(np.array_equal(actual, previous), "Different bit patterns in prefix")


def release_one(directory, item, data):
    key = item["id"]
    row = {
        k: item[k]
        for k in (
            "id",
            "short_id",
            "definition_hash",
            "model",
            "expected_sign",
            "train",
            "validation",
            "status",
        )
    }
    require(
        row["status"] == "SELECTED"
        and key[:8] == item["short_id"]
        and len(key) == 64
        and all(c in "0123456789abcdef" for c in key),
        "Invalid factor ID or decision",
    )
    definition = read(WORK / "definitions" / (key + ".json"))
    require(definition_hash(definition) == item["definition_hash"], "Mutation after freeze")
    spec = Factor.from_dict(definition, enforce_expected_sign=True)
    require(
        spec.expected_sign == item["expected_sign"] and list(spec.fields) == item["fields"],
        "Different sign or inputs",
    )
    source = WORK / "development" / (key + ".parquet")
    require(file_hash(source) == item["development_sha256"], "Development values changed")
    earlier = pd.read_parquet(source)
    values, _ = run_sandbox(spec, data, validate=False)
    require(list(values) == COLUMNS and not np.isinf(values.value).any(), "Invalid score")
    same_prefix(values, earlier)
    values.value *= spec.expected_sign
    path = directory / (item["short_id"] + ".parquet")
    values.to_parquet(path, index=False)
    path.chmod(0o444)
    pd.testing.assert_frame_equal(values, pd.read_parquet(path), check_exact=True)
    return row | {
        "file": path.name,
        "sha256": file_hash(path),
        "rows": len(values),
        "oriented": True,
        "development_exact_rows": len(earlier),
        "observed": int(values.value.notna().sum()),
    }


def publish(selected, target):
    require(not target.exists() and not target.is_symlink(), "Existing hand-off is immutable")
    data = load_inputs(selected) if selected else None
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".multisource-") as work:
        directory = Path(work) / "export"
        directory.mkdir()
        factors = [release_one(directory, item, data) for item in selected]
        manifest = {"columns": COLUMNS, "factors": factors}
        dest = directory / "manifest.json"
        freeze(dest, manifest)
        dest.chmod(0o444)
        directory.rename(target)
        target.chmod(0o555)
    return manifest


def export():
    frozen = read(WORK / "frozen.json")
    path = (EVIDENCE / "frozen.json").relative_to(ROOT)
    committed = json.loads(
        subprocess.check_output(["git", "show", "HEAD:" + str(path)], cwd=ROOT)
    )
    require(
        digest(frozen) == digest(committed) == digest(read(EVIDENCE / "frozen.json")),
        "Uncommitted decisions",
    )
    manifest = publish(frozen["selected"], TARGET)
    result = manifest | {"manifest_sha256": file_hash(TARGET / "manifest.json")}
    freeze(EVIDENCE / "release.json", result)
    print("Released", len(manifest["factors"]), result["manifest_sha256"])
