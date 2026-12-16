"""Typed, replayable model messages. Validation never manufactures an absent binding."""

from __future__ import annotations

import json
from .state import digest, freeze, read, Blocked
from .contracts import source_hash


class ProtocolError(ValueError):
    """The provider completed a request, but its reply violated the contract."""


def _object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ProtocolError("Duplicate JSON field")
        result[k] = v
    return result


def _number(token):
    import math

    value = float(token)
    if not math.isfinite(value):
        raise ProtocolError("Non-finite JSON number")
    return value


def _reject(value):
    raise ProtocolError("Non-finite JSON number")


def document(raw):
    obj = json.loads(
        raw, object_pairs_hook=_object, parse_constant=_reject, parse_float=_number
    )
    if not isinstance(obj, dict):
        raise ProtocolError("Expected a single JSON object")
    return obj


def analyses(raw, entries):
    obj = document(raw)
    if set(obj) != {"analyses", "summary"} or not isinstance(obj["analyses"], list):
        raise ProtocolError("One analyses array and one summary are required")

    def bounded(v):
        if not isinstance(v, str) or not v.strip():
            raise ProtocolError("Feedback text cannot be empty")
        return v.strip()[:500]

    observed = []
    for item in obj["analyses"]:
        if not isinstance(item, dict) or set(item) != {
            "candidate_id",
            "definition_hash",
            "analysis",
        }:
            raise ProtocolError("Incomplete feedback member")
        item["analysis"] = bounded(item["analysis"])
        observed.append((item["candidate_id"], item["definition_hash"]))
    if sorted(observed) != sorted((x["candidate_id"], x["definition_hash"]) for x in entries):
        raise ProtocolError("Each reviewed definition must be identified exactly once")
    return {"analyses": obj["analyses"], "summary": bounded(obj["summary"])}


def exchange(search, label, request, validate, *, diverse=False):
    """Retry malformed *completed* replies only. Transport errors stay in the ledger."""
    maximum = search.config.get("format_corrections", 0)
    if type(maximum) is not int or maximum not in (0, 1):
        raise ValueError("Allowed format corrections are zero or one")
    identity = [search.out.name, search.config.get("run_identity")]
    key = digest([identity, label, request, diverse])
    checkpoint = search.out / "exchanges" / f"{key}.json"
    if checkpoint.exists():
        doc = read(checkpoint)
        step = doc.get("step")
        try:
            receipt = read(search.request_dir / f"{digest(identity + [step])}.json")
            if (
                doc["key"] != key
                or step not in [label, [*label, "format_correction", 1]]
                or source_hash(doc["raw"]) != doc["response_hash"]
                or receipt["response_sha256"] != doc["response_hash"]
                or receipt["task_hash"] != search.task_spec.hash
                or receipt["status"] != "COMPLETE"
                or receipt["prompt_sha256"] != digest(_prompt(request, step != label))
                or not receipt.get("response_id")
                or receipt["model"] != search.config["model"]
                or not receipt.get("request_hash")
                or any(
                    receipt[k] != doc["meta"][k]
                    for k in ("request_hash", "response_id", "model")
                )
            ):
                raise ValueError("Exchange mismatch")
            document(doc["raw"])
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise Blocked(
                "CHECKPOINT_INTEGRITY", "Missing or inconsistent request evidence"
            ) from exc
        return validate(doc["raw"]), doc["meta"]
    for attempt in range(maximum + 1):
        stage = label if not attempt else [*label, "format_correction", attempt]
        raw, meta = search.ask(
            stage, _prompt(request, attempt), structured=True, diverse=diverse
        )
        try:
            if maximum:
                document(raw)
            result = validate(raw)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            if maximum:
                freeze(
                    search.out / "protocol_errors" / f"{key}-{attempt}.json",
                    {
                        "step": stage,
                        "kind": type(error).__name__,
                        "response_sha256": source_hash(raw),
                        "request_hash": meta.get("request_hash"),
                        "expected_schema_sha256": digest(request.splitlines()[-1]),
                    },
                )
            if attempt >= maximum:
                if isinstance(error, ValueError):
                    raise
                raise ProtocolError("Unexpected structure in response") from error
            continue
        if maximum:
            freeze(
                checkpoint,
                {
                    "key": key,
                    "step": stage,
                    "raw": raw,
                    "response_hash": source_hash(raw),
                    "meta": meta,
                },
            )
        return result, meta


def _prompt(request, correction):
    if not correction:
        return request
    lead, contract = request.rsplit("\n", 1)
    return (
        lead + "\nYour previous output failed the JSON contract. Regenerate this same task. "
        "Return exactly required_response as JSON, preserving all binding IDs. No prose or markdown.\n"
        + contract
    )


def verify_saved(search):
    """Check completed reviews too, even when their trials would otherwise be skipped."""
    for file in (search.out / "exchanges").glob("*.json"):
        try:
            doc = read(file)
            identity = [search.out.name, search.config["run_identity"], doc["step"]]
            receipt = read(search.request_dir / f"{digest(identity)}.json")
            if (
                doc["key"] != file.stem
                or receipt["status"] != "COMPLETE"
                or receipt["response_sha256"] != source_hash(doc["raw"])
                or receipt["task_hash"] != search.task_spec.hash
                or receipt["model"] != search.config["model"]
                or any(
                    not receipt[k] or receipt[k] != doc["meta"][k]
                    for k in ("request_hash", "response_id", "model")
                )
            ):
                raise ValueError("Model evidence mismatch")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Blocked("CHECKPOINT_INTEGRITY", "Unverifiable prior exchange") from exc
