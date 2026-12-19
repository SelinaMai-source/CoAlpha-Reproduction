"""Direction declarations are immutable economic metadata, independent of source deduplication."""

import json
from pathlib import Path

import pytest
from coalpha import contracts
from coalpha.factor import Factor
from coalpha.paper import paper_task
from coalpha.prompts import SIGN_INSTRUCTIONS, SIGN_REVIEW, Prompts, contract_version

TASK = paper_task("deepseek_reproduction", 10)
CODE = "def f(df):\n    return df.close"
BASE = {"code": CODE, "mechanism": "fixture", "fields": ["close"], "window": 1}
SIGNED = dict(
    BASE, expected_sign=-1, mechanism="Higher levels predict lower subsequent returns."
)
BINDING = contracts.identity("local", CODE, TASK, BASE)


def test_legacy_identity_and_serialization_are_byte_stable():
    factor = Factor.from_dict(BASE)
    assert factor.expected_sign is None
    assert factor.registered() == {
        **BASE,
        "fields": ("close",),
        "kind": "STOCK_CROSS_SECTIONAL",
        "clock": "close",
        "timing": None,
        "ast_hash": "e6a58c156a8b02386d58e7f50575c0d198b3ee7840113b83067edab9607bf860",
    }
    assert contracts.definition_hash(factor.registered()) == (
        "fd82d41cb36d0f1ca93d3d6305e1ce70a9d2062c01f4f0388b168d058842ec59"
    )
    assert contract_version() == contract_version(False) == "slot-json-v5"
    assert contract_version(True) == "slot-json-v6"
    with pytest.raises(ValueError, match="boolean"):
        contract_version("false")


def test_change_of_sign_rebinds_definition_and_preserves_source_identity():
    hashes = set()
    ast_hashes = set()
    for value in [None, -1, 1]:
        row = dict(BASE, expected_sign=value)
        spec = Factor.from_dict(row)
        signed = spec.registered()
        assert signed.get("expected_sign") == value
        assert Factor.from_dict(signed) == spec
        hashes.add(contracts.definition_hash(signed))
        ast_hashes.add(spec.ast_hash)
        assert (
            contracts.identity("a", CODE, TASK, signed)["source_hash"] == BINDING["source_hash"]
        )
    assert len(hashes) == 3 and len(ast_hashes) == 1


@pytest.mark.parametrize("sign", [True, False, "1", "-1", 0, 2, -2, 1.0, -1.0, {}, [1]])
def test_reject_type_coercion_before_binding_or_serialization(sign):
    invalid = dict(SIGNED, expected_sign=sign)
    with pytest.raises(ValueError, match="expected_sign"):
        Factor(**invalid)
    with pytest.raises(ValueError, match="expected_sign"):
        Factor.from_dict(invalid)
    with pytest.raises(ValueError, match="expected_sign"):
        contracts.bind_proposals(json.dumps(invalid), TASK, ["a"], enforce_expected_sign=True)
    repair = {"slot_index": 0, "replacement": invalid}
    with pytest.raises(ValueError, match="expected_sign"):
        contracts.bind_proposals(
            json.dumps(repair), TASK, ["a"], repair=BINDING, enforce_expected_sign=True
        )


@pytest.mark.parametrize("row", [BASE, dict(BASE, expected_sign=None)])
def test_strict_release_rejects_absent_declaration_in_generation_and_repair(row):
    with pytest.raises(ValueError, match="expected_sign"):
        Factor.from_dict(row, enforce_expected_sign=True)
    with pytest.raises(ValueError, match="expected_sign"):
        contracts.proposals(
            json.dumps({"factors": [SIGNED, row]}), TASK, ["a", "b"], enforce_expected_sign=True
        )
    with pytest.raises(ValueError, match="expected_sign"):
        contracts.bind_proposals(
            json.dumps({"replacement": row}),
            TASK,
            ["a"],
            repair=BINDING,
            enforce_expected_sign=True,
        )


@pytest.mark.parametrize(
    "reply", [CODE, f"<function 1>{CODE}</function 1>", "expected_sign=-1\n" + CODE]
)
def test_strict_code_fallback_cannot_bypass_declaration(reply):
    for binding in (None, BINDING):
        with pytest.raises(ValueError, match="expected_sign"):
            contracts.bind_proposals(
                reply, TASK, ["a"], repair=binding, enforce_expected_sign=True
            )
    assert contracts.bind_proposals(CODE, TASK, ["a"])["a"]["code"] == CODE


def test_strict_proposals_bind_each_sign_and_preserve_repair_sign():
    reply = {
        "factors": [dict(SIGNED, slot_index=1), dict(SIGNED, slot_index=0, expected_sign=1)]
    }
    bound = contracts.proposals(json.dumps(reply), TASK, ["a", "b"], enforce_expected_sign=True)
    assert [bound[k]["expected_sign"] for k in ["a", "b"]] == [1, -1]
    repaired = contracts.bind_proposals(
        json.dumps({"slot_index": 0, "replacement": SIGNED}),
        TASK,
        ["a"],
        repair=BINDING,
        enforce_expected_sign=True,
    )
    assert Factor.from_dict(repaired, enforce_expected_sign=True).expected_sign == -1
    with pytest.raises(ValueError, match="mechanism"):
        contracts.bind_proposals(
            json.dumps(dict(SIGNED, mechanism="  ")), TASK, ["a"], enforce_expected_sign=True
        )
    duplicate = json.dumps(SIGNED)[:-1] + ', "expected_sign": 1}'
    with pytest.raises(ValueError, match="Duplicate"):
        contracts.bind_proposals(duplicate, TASK, ["a"], enforce_expected_sign=True)


def test_slot_prompt_covers_presets_repair_review_and_leaves_feedback_unchanged():
    original = contracts.generation_schema(TASK, ["a"], BASE)
    strict = contracts.generation_schema(TASK, ["a"], BASE, enforce_expected_sign=True)
    assert "expected_sign" not in original["factors"][0]
    assert strict["factors"][0]["expected_sign"] in (-1, 1)
    for example in [original, {"slot_index": 0, "replacement": SIGNED}]:
        prompt = TASK.annotate("generate", example, enforce_expected_sign=True)
        assert SIGN_INSTRUCTIONS in prompt
        schema = json.loads(prompt.splitlines()[-1])["required_response"]
        if example is original:
            assert schema == strict
        else:
            assert schema["replacement"]["expected_sign"] == -1
    assert "expected_sign" not in original["factors"][0]
    review = contracts.review_schema(TASK, [BINDING])
    text = contracts.slot_prompt(TASK, "judge", review, enforce_expected_sign=True)
    assert SIGN_REVIEW in text and "FLAG" in text
    assert json.loads(text.splitlines()[-1])["required_response"] == review
    assert "expected_sign" not in TASK.annotate("generate", original)
    feedback = {"analyses": [], "summary": "note"}
    assert TASK.annotate("feedback", feedback) == TASK.annotate(
        "feedback", feedback, enforce_expected_sign=True
    )


def test_prompt_roles_check_the_implemented_direction_once():
    templates = Prompts(Path(__file__).resolve().parents[1], ["close"], 10)
    assert SIGN_INSTRUCTIONS in templates.generate(
        "market_cycle", 1, enforce_expected_sign=True
    )
    assert SIGN_INSTRUCTIONS in templates.evolution(
        "mutation", "market_cycle", CODE, enforce_expected_sign=True
    )
    for role in ("code_quality_agent", "judge_agent"):
        quality = templates.quality(role, CODE, definition=SIGNED)
        assert SIGN_REVIEW in quality and '"expected_sign": -1' in quality
        prompt = contracts.slot_prompt(
            TASK, quality, contracts.review_schema(TASK, [BINDING]), enforce_expected_sign=True
        )
        assert prompt.count(SIGN_REVIEW) == 1
    for role in ("logic_improvement_agent", "code_repair_agent"):
        assert SIGN_INSTRUCTIONS in templates.quality(role, CODE, definition=SIGNED)
