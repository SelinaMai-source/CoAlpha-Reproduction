"""Read a factor-only checkout without importing any code from it."""

from pathlib import Path

import pandas as pd

from . import routing
from .contracts import API_VERSION, framework_identity, source_hash
from .data import MEMBER_SCOPE
from .factor import Factor, Sandbox
from .state import Blocked, atomic, file_hash, read

MANIFEST = "archive-manifest.json"


def contained(folder, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Archive entry must be relative")
    path = folder / name
    if not path.resolve().is_relative_to(folder) or path.is_symlink() or not path.is_file():
        raise ValueError("Archive file is absent or points outside the archive")
    return path


def artifact_rows(document, collection):
    rows = document.get(collection) if isinstance(document, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Invalid factor collection")
    return rows


def load(folder):
    folder = Path(folder).resolve()
    manifest = read(contained(folder, MANIFEST))
    if (
        manifest.get("schema_version") != 1
        or manifest.get("framework_api_version") != API_VERSION
    ):
        raise ValueError("Archive manifest version is unsupported")
    verified = manifest["preserved_files_sha256"]
    for name, checksum in verified.items():
        if file_hash(contained(folder, name)) != checksum:
            raise ValueError(f"Historical artifact bytes changed: {name}")
    found = {}
    for source in manifest["candidate_sources"]:
        name, collection = source["file"], source["collection"]
        if name not in verified:
            raise ValueError("Candidate file is outside the checksummed evidence")
        for row in artifact_rows(read(contained(folder, name)), collection):
            key = row.get("factor_id", row.get("id"))
            if not isinstance(key, str) or not key or key in found:
                raise ValueError("Missing or duplicate archived candidate ID")
            found[key] = row
    indexed = {r["id"]: r for r in manifest["records"]}
    if len(indexed) != len(manifest["records"]) or set(found) != set(indexed):
        raise ValueError("Archive inventory and candidate IDs differ")
    for key, row in found.items():
        expected = indexed[key]
        if row.get("status") != expected["status"]:
            raise ValueError("Archived status changed")
        definition = row.get("definition") or {}
        code = definition.get("code")
        actual = source_hash(code) if isinstance(code, str) else None
        declared = row.get("code_sha256", row.get("source_sha256"))
        if actual != expected["source_hash"] or (actual and declared and actual != declared):
            raise ValueError("Archived source hash differs")
    return manifest, found


def compute_one(root, manifest, rows, factor_id, inputs, output, *, diagnostic=False):
    if factor_id not in rows:
        raise ValueError("Unknown factor ID")
    row = rows[factor_id]
    declaration = next(x for x in manifest["records"] if x["id"] == factor_id)
    if not diagnostic:
        raise Blocked(
            "LOGIC_UNVERIFIED", "Legacy archive calculation requires explicit diagnostic mode"
        )
    if row.get("status") in {"REJECTED", "DUPLICATE", "GENERATED_PENDING_AUDIT"}:
        raise Blocked("ARCHIVED_REJECTION", "Candidate is not eligible for numeric replay")
    definition = row.get("definition")
    if not isinstance(definition, dict):
        raise ValueError("The selected historical item has no executable registered formula")
    spec = Factor.from_dict(
        definition
        | (
            {"kind": "TIMING_DAY", "clock": "close"}
            if row.get("family") and "kind" not in definition
            else {}
        )
    )
    if spec.ast_hash != row.get("ast_hash"):
        raise ValueError("Archived AST fingerprint differs")
    engine = Sandbox(root)
    engine.probe()
    frame = pd.read_parquet(inputs)
    keys = ["date"] if spec.kind == "TIMING_DAY" else ["date", "instrument_id"]
    required = keys + list(spec.fields)
    if spec.kind != "TIMING_DAY" and spec.stock_scope is not None:
        required.append(MEMBER_SCOPE)
    if set(required) - set(frame):
        raise ValueError("Input file is missing the historical formula's fields")
    if spec.kind == "TIMING_DAY":
        candidate = {k: definition[k] for k in ("code", "fields", "window", "mechanism")}
        spec = routing.definition(candidate, row["family"], allowed=spec.fields)
        values, checks = routing.verified_values(
            engine, spec, frame[required].sort_values("date")
        )
    else:
        values, checks = engine.validate_values(spec, frame[required], enforce_window=True)
    atomic(output, lambda temp: values.to_parquet(temp, index=False))
    return {
        "status": "COMPUTED_DIAGNOSTIC_LOGIC_UNVERIFIED",
        "factor_id": factor_id,
        "original_status": row["status"],
        "source_hash": declaration["source_hash"],
        "input_sha256": file_hash(inputs),
        "output_sha256": file_hash(output),
        "checks": checks,
    }


def describe(root, manifest, rows):
    from collections import Counter

    actual = framework_identity(root)
    if manifest["framework_source_tree_sha256"] != actual["source_tree_sha256"]:
        raise Blocked(
            "FRAMEWORK_VERSION_MISMATCH",
            "Use the manifest's pinned main framework to replay this archive",
        )
    return {
        "status": "ARCHIVE_INTEGRITY_VERIFIED",
        "framework": actual,
        "framework_commit_pinned": manifest["archive_reader_framework_commit"],
        "module_source": str(Path(__file__).resolve()),
        "count": len(rows),
        "states": dict(Counter(r["status"] for r in rows.values())),
    }


def reviewed_parent(root, folder, task, provenance):
    """Bind this single historical replay to the independent receipt in main."""
    from .contracts import definition_hash

    manifest, rows = load(folder)
    receipt = read(root / "results/v3/parent.json")
    if (
        manifest.get("origin") != "COGALPHA_SEARCH"
        or len(rows) != 1
        or "parent-evidence.json" not in manifest["preserved_files_sha256"]
        or read(contained(Path(folder).resolve(), "parent-evidence.json")) != receipt
    ):
        raise ValueError("Expected one search-generated parent with matching evidence")
    row = next(iter(rows.values()))
    spec = Factor.from_dict(row["definition"])
    binding = {
        "candidate_id": row["parent_trial"],
        "task_hash": task.hash,
        "source_hash": source_hash(spec.code),
        "definition_hash": definition_hash(spec.registered()),
    }
    if (
        row["status"] != "QUALIFIED_INITIAL_PARENT_ONLY"
        or not receipt["qualified_initial_parent"]
        or receipt["elite"]
        or row["direction"] != receipt["direction"]
        or spec.ast_hash != row["ast_hash"]
        or receipt["factor_id"] != binding["candidate_id"]
        or any(receipt[k] != binding[k] for k in ("source_hash", "definition_hash"))
    ):
        raise ValueError("Archived identity or direction changed")
    reviews = receipt["review_roles"]
    if (
        len(reviews) != 2
        or {r["role"] for r in reviews} != {"judge_agent", "code_quality_agent"}
        or any(
            r["verdict"] != "PASS" or any(r.get(k) != v for k, v in binding.items())
            for r in reviews
        )
    ):
        raise ValueError("Missing bound reviews")
    historical = receipt["initial_parent_diagnostic"]
    if (
        historical["dataset_sha256"] != provenance["bars_sha256"]
        or historical["data_provider_identity"] != provenance["provider_identity"]
    ):
        raise Blocked(
            "BLOCKED_DATA_IDENTITY", "Replay requires the original diagnostic data snapshot"
        )
    return spec.registered() | {
        "factor_id": row["parent_trial"],
        "direction": row["direction"],
        **binding,
    }
