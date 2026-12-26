"""Rebind a malformed JSON envelope without another generation request."""

from coalpha.micro_panel import require
from coalpha.state import digest, freeze, read
from studies.masked_pro.recover import decode

from .provider import restored


def recover(search, label, slots):
    failed = search.trials / (digest([*label, "parse"]) + ".json")
    if not failed.exists():
        return False
    folder = search.out
    batch = read(folder / "batches" / (digest(label) + ".json"))
    require(
        read(failed)["status"] == "INVALID_RESPONSE"
        and batch["bound_count"] == 0
        and batch["requested_count"] == slots
        and batch["label"] == label,
        "Only a rejected initial envelope can be recovered",
    )
    identity = [folder.name, search.config["run_identity"], label]
    receipt = read(search.request_dir / (digest(identity) + ".json"))
    require(
        receipt["step"] == label
        and receipt["status"] == "COMPLETE"
        and receipt["task_hash"] == search.task_spec.hash,
        "Unexpected saved response",
    )
    payload, meta = restored(search.config["model"], receipt)
    require(payload["complete"], "Incomplete proposal batch")
    keys = {digest([*label, i]): [*label, i] for i in range(slots)}
    # This decoder checks the literal serialized body of every function and mechanism.
    rows = decode(payload["text"], search.task_spec, keys)
    freeze(
        folder / "recovered.json",
        {
            "response_sha256": receipt["response_sha256"],
            "batch_digest": digest(batch),
            "bound_digest": digest(rows),
            "slot_ids": list(keys),
            "expected_signs": [rows[k]["expected_sign"] for k in keys],
            "method": "metadata_quotes_only",
        },
    )
    for key, trial in keys.items():
        search.check(trial, rows[key], label[2], [], "initial", meta)
    return True
