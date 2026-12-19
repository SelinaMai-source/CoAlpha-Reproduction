"""Immutable task semantics and version-bound model response contracts."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

from .prompts import parse_json, sign_guidance
from .state import Blocked, digest, file_hash, freeze, read

SCHEMA_VERSION = 2
API_VERSION = "2.0"
MODES = {"paper_reference", "method_reproduction", "routing_research"}


@dataclass(frozen=True)
class TaskSpec:
    mode: str
    fields: dict
    objective: dict
    facts: list
    hypotheses: list
    comparison: dict | None = None

    def __post_init__(self):
        if self.mode not in MODES or not isinstance(self.fields, dict) or not self.fields:
            raise ValueError("TASK_CONTRACT_INCOMPLETE: mode and fields")
        for item in self.fields.values():
            if (not isinstance(item, dict) or any(not _text(item.get(k)) for k in
                    ("meaning", "unit", "visible_at", "role"))
                    or type(item.get("history")) is not int or item["history"] < 1):
                raise ValueError("TASK_CONTRACT_INCOMPLETE: field semantics, units, time, history and role")
        if (not isinstance(self.objective, dict) or any(not _text(self.objective.get(k)) for k in
                ("meaning", "costs", "normalization", "maturity"))
                or type(self.objective.get("horizon")) is not int or self.objective["horizon"] < 1):
            raise ValueError("TASK_CONTRACT_INCOMPLETE: target, horizon, maturity, costs and normalization")
        if not all(isinstance(x, list) and x and all(_text(v) for v in x)
                   for x in (self.facts, self.hypotheses)):
            raise ValueError("TASK_CONTRACT_INCOMPLETE: list facts and testable hypotheses separately")
        if self.mode == "routing_research":
            if (not isinstance(self.comparison, dict) or any(not _text(self.comparison.get(k))
                    for k in ("A", "B", "only_difference")) or self.comparison["A"] == self.comparison["B"]
                    or self.objective.get("role") != "EXPERT_B_MINUS_A"
                    or any(x["role"] != "STATE_INPUT" for x in self.fields.values())):
                raise ValueError("TASK_CONTRACT_INCOMPLETE: explicit A/B actions, only difference and B-minus-A target")
        elif self.comparison is not None or self.objective.get("role") != "STOCK_FORWARD_RETURN":
            raise ValueError("Stock tasks require a stock-level forward return target")

    def as_dict(self):
        return {"schema_version": SCHEMA_VERSION, "mode": self.mode,
                "observation": "date" if self.mode == "routing_research" else "stock_cross_section",
                "fields": self.fields, "objective": self.objective, "facts": self.facts,
                "hypotheses": self.hypotheses, "comparison": self.comparison}

    @classmethod
    def from_dict(cls, obj):
        if not isinstance(obj, dict) or obj.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("TASK_CONTRACT_INCOMPLETE: supply a schema_version 2 task")
        task = cls(*(obj.get(k) for k in ("mode", "fields", "objective", "facts", "hypotheses", "comparison")))
        if task.as_dict() != obj:
            raise ValueError("Task metadata does not match its observation mode or schema")
        return task

    @property
    def hash(self):
        return digest(self.as_dict())

    def annotate(self, prompt, response, *, enforce_expected_sign=False):
        return slot_prompt(self, prompt, response, enforce_expected_sign=enforce_expected_sign)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_expected_sign(value, *, required=False):
    """Only JSON integers are admissible. Python bool and float compare equal to 1."""
    if value is None and not required:
        return
    if type(value) is not int or value not in (-1, 1):
        raise ValueError("expected_sign must be the integer 1 or -1")


def _check_declaration(row, required):
    validate_expected_sign(row.get("expected_sign"), required=required)
    if required and not _text(row.get("mechanism")):
        raise ValueError("A signed definition requires a nonempty mechanism")


def identity(candidate_id, code, task, definition=None):
    if not _text(candidate_id) or not isinstance(code, str):
        raise ValueError("Candidate identity requires a code string and an ID")
    ref = {"candidate_id": candidate_id, "source_hash": source_hash(code), "task_hash": task.hash}
    if definition is not None:
        ref["definition_hash"] = definition_hash(definition)
    return ref


def definition_hash(definition):
    fields = ("code","mechanism","fields","window","kind","clock","timing","dependency","warmup","initialization","stock_scope")
    if definition.get("expected_sign") is not None:
        fields += ("expected_sign",)
    defaults = {"kind":"STOCK_CROSS_SECTIONAL","clock":"close"}
    return digest({k:definition.get(k,defaults.get(k)) for k in fields})


def _signed_example(example):
    sign = example.get("expected_sign")
    return dict(example, expected_sign=sign if type(sign) is int and sign in (-1, 1) else 1)


def generation_schema(task, ids, example, *, enforce_expected_sign=False):
    """Provider-facing schema. The caller retains ordered slot identities."""
    if enforce_expected_sign:
        example = _signed_example(example)
    return {"factors": [dict(example, slot_index=i) for i, _ in enumerate(ids)]}


def proposals(text, task, ids, *, enforce_expected_sign=False):
    return bind_proposals(text, task, ids, enforce_expected_sign=enforce_expected_sign)


def review_schema(task, bindings):
    return {"reviews": [{"slot_index": i, "verdict": "PASS or FLAG", "reason": "concise reason",
                       "target_role": task.objective["role"], "inputs_are_expert_returns": False}
                       for i, _ in enumerate(bindings)]}


def reviews(text, task, bindings, *, complete=True):
    if not complete:
        raise ValueError("REVIEW_RESPONSE_INVALID: empty or truncated reply")
    reply = parse_json(text)
    expected = {x["candidate_id"]: x for x in bindings}
    if not isinstance(reply, dict) or set(reply) != {"reviews"} or not isinstance(reply["reviews"], list):
        raise ValueError("REVIEW_RESPONSE_INVALID: review list required")
    observed = {}
    for item in reply["reviews"]:
        if not isinstance(item, dict):
            raise ValueError("REVIEW_RESPONSE_INVALID: review must be object")
        key = item.get("candidate_id")
        if (not isinstance(key, str) or key not in expected or key in observed
                or any(item.get(k) != v for k, v in expected[key].items())):
            raise ValueError("REVIEW_ID_INVALID: unknown, duplicate or stale binding")
        if (set(item) != set(expected[key]) | {"verdict", "reason", "target_role", "inputs_are_expert_returns"}
                or item["verdict"] not in ("PASS", "FLAG") or not _text(item["reason"])
                or type(item["inputs_are_expert_returns"]) is not bool or not _text(item["target_role"])):
            raise ValueError("REVIEW_RESPONSE_INVALID: verdict or semantic fields")
        correct = item["target_role"] == task.objective["role"] and not item["inputs_are_expert_returns"]
        observed[key] = item | {"verdict": item["verdict"] if correct else "FLAG", "semantics_match": correct}
    if set(observed) != set(expected):
        raise ValueError("REVIEW_ID_INVALID: missing candidate review")
    return observed


def replacement(text, binding, *, enforce_expected_sign=False):
    if enforce_expected_sign:
        from .exchange import document

        result = document(text)
    else:
        result = parse_json(text)
    if (not isinstance(result, dict) or set(result) != set(binding) | {"replacement"}
            or any(result[k] != v for k, v in binding.items())
            or not isinstance(result["replacement"], dict)):
        raise ValueError("Repair must bind to the exact reviewed source and task")
    _check_declaration(result["replacement"], enforce_expected_sign)
    code = result["replacement"].get("code")
    if not isinstance(code,str):
        raise ValueError("Repair requires a new complete definition")
    if "definition_hash" in binding:
        same = definition_hash(result["replacement"]) == binding["definition_hash"]
    else:
        same = source_hash(code) == binding["source_hash"]
    if same:
        raise ValueError("Repair left the definition unchanged")
    return result["replacement"]


def source_hash(code):
    return sha256(code.encode()).hexdigest()


def framework_identity(root):
    source = Path(__file__).resolve().parent
    prompts = root / "upstream/prompts"
    files = {str(p.relative_to(source)): file_hash(p) for p in sorted(source.glob("*.py"))}
    templates = {str(p.relative_to(prompts)): file_hash(p) for p in sorted(prompts.rglob("*.md"))}
    return {"api_version": API_VERSION, "source_tree_sha256": digest(files),
            "prompt_tree_sha256": digest(templates)}


def bind_run(path, *, task, framework, data, config, model, parent=None):
    snapshot = {"schema_version": SCHEMA_VERSION, "framework": framework, "task_spec": task.as_dict(),
                "task_hash": task.hash, "data": data, "config": config, "model": model,
                "parent_run_id": parent}
    if path.exists() and read(path) != snapshot:
        raise Blocked("RUN_IDENTITY_MISMATCH", "Use a new run ID and keep the old checkpoint as a read-only parent")
    freeze(path, snapshot)
    return digest(snapshot)


# Full identities stay in the local evidence store in both protocol versions.
def slot_prompt(task, text, example, *, enforce_expected_sign=False):
    if enforce_expected_sign:
        if "factors" in example:
            example = dict(example, factors=[_signed_example(row) for row in example["factors"]])
        elif "replacement" in example:
            example = dict(example, replacement=_signed_example(example["replacement"]))
        elif "code" in example:
            example = _signed_example(example)
        if any(k in example for k in ("factors", "replacement", "code", "reviews")):
            text = sign_guidance(text, review="reviews" in example)
    return (
        text
        + "\n"
        + json.dumps(
            {"task_spec": task.as_dict(), "required_response": example},
            sort_keys=True,
            ensure_ascii=False,
        )
    )


def slots(rows, count, *, ordered=False):
    if (
        not isinstance(rows, list)
        or len(rows) != count
        or not all(isinstance(x, dict) for x in rows)
    ):
        raise ValueError("Expected exactly one object per requested slot")
    positional = all("slot_index" not in x for x in rows) and (ordered or count == 1)
    indexed = {}
    for pos, row in enumerate(rows):
        idx = pos if positional else row.get("slot_index")
        if type(idx) != int or not 0 <= idx < count or idx in indexed:
            raise ValueError("Unknown, duplicate or ambiguous slot")
        if set(row) & {
            "candidate_id",
            "task_hash",
            "source_hash",
            "definition_hash",
            "factor_id",
            "ast_hash",
        }:
            raise ValueError("Model-supplied identity is not accepted")
        indexed[idx] = {k: v for k, v in row.items() if k != "slot_index"}
    return [indexed[i] for i in range(count)]


def bind_batch_reviews(raw, task, bindings, *, complete):
    """Batch review must explicitly attest to the task's semantic roles."""
    from .exchange import document

    if not complete:
        raise ValueError("REVIEW_RESPONSE_INVALID: empty or truncated reply")
    data = document(raw)
    if set(data) != {"reviews"}:
        raise ValueError("Expected a reviews array")
    items = slots(data["reviews"], len(bindings))
    local = [binding | item for binding, item in zip(bindings, items, strict=True)]
    return reviews(json.dumps({"reviews": local}), task, bindings)


def bind_review(raw, task, binding):
    from .exchange import document

    data = document(raw)
    if set(data) != {"reviews"}:
        raise ValueError("Expected a reviews array")
    (item,) = slots(data["reviews"], 1)
    # Reviewers must supply their actual verdict and rationale. Optional
    # semantic claims, when present, are checked against the immutable task.
    defaults = {"target_role": task.objective["role"], "inputs_are_expert_returns": False}
    record = reviews(json.dumps({"reviews": [binding | defaults | item]}), task, [binding])[
        binding["candidate_id"]
    ]
    record["semantic_fields_supplied"] = all(k in item for k in defaults)
    for key in defaults:
        if key not in item:
            record.pop(key)
    if not record["semantic_fields_supplied"] and record["semantics_match"]:
        record["semantics_match"] = None
    return record


def bind_proposals(raw, task, ids, *, repair=None, enforce_expected_sign=False):
    from .exchange import document, code_blocks

    try:
        obj = document(raw)
    except json.JSONDecodeError:
        if enforce_expected_sign:
            raise ValueError("A JSON definition with expected_sign is required") from None
        # Never try to extract code from a malformed JSON envelope.
        if raw.lstrip().startswith(("{", "[")):
            raise
        rows = code_blocks(raw)
    else:
        if len(ids) == 1 and "code" in obj:
            rows = [obj]
        elif repair is None:
            if set(obj) != {"factors"}:
                raise ValueError("Expected factors")
            rows = obj["factors"]
        else:
            (obj,) = slots([obj], 1)
            if set(obj) != {"replacement"}:
                raise ValueError("Expected one replacement object")
            rows = [obj["replacement"]]
    bound = {}
    for key, row in zip(ids, slots(rows, len(ids), ordered=True), strict=True):
        _check_declaration(row, enforce_expected_sign)
        code = row.get("code")
        if not _text(code) or len(code) > 40000:
            raise ValueError("Expected bounded source")
        if "fields" not in row:
            import ast

            try:
                tree = ast.parse(code)
            except SyntaxError:
                row["fields"] = []  # Hand the source to the bounded repair path.
            else:
                mentions = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
                mentions.update(
                    n.value
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                )
                row["fields"] = [k for k in task.fields if k in mentions]
        row.setdefault("mechanism", "Code only. Economic rationale unspecified.")
        row.setdefault("window", 1)
        if task.mode != "routing_research":
            row.setdefault("stock_scope", "instrument")
            row.setdefault("dependency", "finite")
            row.setdefault("kind", "STOCK_CROSS_SECTIONAL")
            row.setdefault("clock", "close")
        bound[key] = row
    if repair is not None:
        return replacement(
            json.dumps(repair | {"replacement": next(iter(bound.values()))}), repair,
            enforce_expected_sign=enforce_expected_sign,
        )
    return bound
