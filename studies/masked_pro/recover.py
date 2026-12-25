"""Conservative recovery for an over-escaped envelope, with no paid regeneration."""

import json
import sqlite3

from coalpha.contracts import bind_proposals, source_hash
from coalpha.state import digest, freeze, read

from .panel import WORK, require


def decode(raw, task, keys):
    """Permit escaped quotes around JSON metadata, never a change to source or mechanism."""
    marker = "__unchanged_python_docstring__"
    require(marker not in raw, "Ambiguous JSON marker")
    triple = r"\"\"\""
    # Only parse envelopes that initial strict decoding rejected.
    try:
        json.loads(raw)
    except json.JSONDecodeError:
        pass
    else:
        raise ValueError("A valid JSON envelope does not need repair")
    fixed = raw.replace(triple, marker).replace(r"\"", '"').replace(marker, triple)
    rows = bind_proposals(fixed, task, keys, enforce_expected_sign=True)
    require(len(rows) == len(keys), "Missing proposals")
    for row in rows.values():
        for name in ("code", "mechanism"):
            literal = json.dumps(row[name], ensure_ascii=False)[1:-1]
            require(literal in raw, "Refuse any source or rationale change")
    return rows


def pending(search, label, count):
    """Keep the original response and failed parse. Rebind the same registered slots."""
    fail = search.trials / f"{digest(label + ['parse'])}.json"
    if not fail.exists():
        return False
    require(read(fail)["status"] == "INVALID_RESPONSE", "Unusable generation")
    receipt = read(
        search.request_dir
        / f"{digest([search.out.name, search.config['run_identity'], label])}.json"
    )
    with sqlite3.connect(f"file:{WORK / 'billing.sqlite3'}?mode=ro", uri=True) as db:
        content, metadata = db.execute(
            "SELECT content,metadata FROM requests WHERE state='done' AND key=?",
            (receipt["request_hash"],),
        ).fetchone()
    raw = json.loads(content)["text"]
    meta = json.loads(metadata)
    require(
        source_hash(raw) == receipt["response_sha256"]
        and receipt["status"] == "COMPLETE"
        and receipt["task_hash"] == search.task_spec.hash
        and receipt["model"] == meta["model"] == search.config["model"]
        and receipt["response_id"] == meta["response_id"],
        "Corrupt receipt",
    )
    slots = {digest(label + [i]): label + [i] for i in range(count)}
    rows = decode(raw, search.task_spec, slots)
    freeze(
        search.out / "recovered.json",
        dict(
            original_sha256=source_hash(raw),
            bound_hash=digest(rows),
            slot_ids=list(slots),
            method="metadata_quotes_only",
        ),
    )
    for key, trial in slots.items():
        search.check(trial, rows[key], label[2], [], "initial", meta)
    return True
