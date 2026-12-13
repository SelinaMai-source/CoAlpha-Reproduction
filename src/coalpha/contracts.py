"""Immutable task semantics and version-bound model response contracts."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

from .prompts import parse_json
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

    def annotate(self, prompt, response):
        return prompt + "\n" + json.dumps({"task_hash": self.hash, "task_spec": self.as_dict(),
                                           "required_response": response}, ensure_ascii=False, sort_keys=True)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def identity(candidate_id, code, task, definition=None):
    if not _text(candidate_id) or not isinstance(code, str):
        raise ValueError("Candidate identity requires a code string and an ID")
    ref = {"candidate_id": candidate_id, "source_hash": source_hash(code), "task_hash": task.hash}
    if definition is not None:
        ref["definition_hash"] = definition_hash(definition)
    return ref


def definition_hash(definition):
    fields = ("code","mechanism","fields","window","kind","clock","timing","dependency","warmup","initialization","stock_scope")
    defaults = {"kind":"STOCK_CROSS_SECTIONAL","clock":"close"}
    return digest({k:definition.get(k,defaults.get(k)) for k in fields})


def generation_schema(task, ids, example):
    return {"task_hash": task.hash, "factors": [{"candidate_id": key, **example} for key in ids]}


def proposals(text, task, ids):
    response = parse_json(text)
    if (not isinstance(response, dict) or set(response) != {"task_hash", "factors"}
            or response["task_hash"] != task.hash or not isinstance(response["factors"], list)):
        raise ValueError("Invalid generation envelope or task hash")
    items = {}
    for value in response["factors"]:
        if not isinstance(value, dict):
            raise ValueError("Generation item must be an object")
        key = value.get("candidate_id")
        if not isinstance(key, str) or key not in ids or key in items:
            raise ValueError("Unknown or duplicate generation candidate ID")
        items[key] = {k: v for k, v in value.items() if k != "candidate_id"}
    return items


def review_schema(task, bindings):
    return {"reviews": [ref | {"verdict": "PASS or FLAG", "reason": "concise reason",
                               "target_role": task.objective["role"],
                               "inputs_are_expert_returns": False} for ref in bindings]}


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


def replacement(text, binding):
    result = parse_json(text)
    if (not isinstance(result, dict) or set(result) != set(binding) | {"replacement"}
            or any(result[k] != v for k, v in binding.items())
            or not isinstance(result["replacement"], dict)):
        raise ValueError("Repair must bind to the exact reviewed source and task")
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
