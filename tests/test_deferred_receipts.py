"""The opt-in transport policy never frees an unknown reservation or repeats a key."""

import pytest
from coalpha import llm
from coalpha.state import Blocked, Ledger


def client_for(root, *, cap=5, scope="formal:gf_light:bounded", unlimited=True):
    db = Ledger(root / "ledger.db", {"paper": 200, "total": 200}, unlimited=unlimited)
    c = llm.Client(
        llm.APIConfig("https://example.invalid/v1", "deepseek-test", "private"), db, "paper"
    )
    c.validation_scope = scope
    c.require_reconciled = True
    c.attempt_limit = cap
    return c


def failure(_client, identity, expected):
    with pytest.raises(Blocked) as err:
        _client.chat("system", "prompt", [identity])
    assert err.value.status == expected


def test_uncertain_key_retained_and_scope_bound(monkeypatch, tmp_path):
    monkeypatch.setenv("COALPHA_DEFER_RECEIPTS", "1")
    replies = iter(
        [
            {},
            {
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "model": "deepseek-test",
                "id": "receipt",
            },
        ]
    )
    monkeypatch.setattr(llm, "call_http", lambda *args: next(replies))
    c = client_for(tmp_path, cap=2)
    assert llm.receipt_policy(c) == "retain_unknown_skip_slot"
    failure(c, "a", "API_RECEIPT_PENDING")
    with c.ledger.transaction() as db:
        s, amount, cost = db.execute("SELECT state,reserved,cost FROM requests").fetchone()
        assert (s, cost) == ("unknown", None) and amount > 0
    failure(c, "a", "API_RECONCILIATION_REQUIRED")
    fresh = client_for(tmp_path, cap=2)
    with pytest.raises(Blocked):
        llm.receipt_policy(fresh)
    failure(fresh, "b", "API_RECONCILIATION_REQUIRED")
    with pytest.raises(Blocked):
        c.ledger.start(
            "paper",
            "new",
            1,
            1,
            require_reconciled=True,
            validation_scope="formal:panel:other",
            pending_receipts=c._pending,
        )
    assert c.chat("system", "prompt", ["b"])[0]["text"] == "ok"
    assert c._consecutive_missing == 0
    failure(c, "c", "FORMAL_REQUEST_LIMIT")
    assert c.ledger.uncertainty() == {"unknown": 1}


def test_receipts_stop_at_third_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("COALPHA_DEFER_RECEIPTS", "1")

    def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr(llm, "call_http", timeout)
    c = client_for(tmp_path, scope="formal:panel:study")
    llm.receipt_policy(c)
    for i in range(3):
        failure(c, i, "API_RECEIPT_PENDING" if i < 2 else "API_RECONCILIATION_REQUIRED")
    assert c.ledger.uncertainty() == {"unknown": 3}


@pytest.mark.parametrize(
    "config",
    [
        {"unlimited": False},
        {"cap": 301},
        {"scope": None},
        {"scope": "formal:paper_reference:study"},
    ],
)
def test_restrict_mode(tmp_path, monkeypatch, config):
    c = client_for(tmp_path, **config)
    monkeypatch.delenv("COALPHA_DEFER_RECEIPTS", raising=False)
    assert llm.receipt_policy(c) == "halt" and not c.defer_receipts
    monkeypatch.setenv("COALPHA_DEFER_RECEIPTS", "1")
    with pytest.raises(ValueError):
        llm.receipt_policy(c)


def test_replay_after_audit_preserves_slot_and_never_rebills(monkeypatch, tmp_path):
    from coalpha.search import IncompleteResponse
    from test_review_and_cycles import make_search

    monkeypatch.setenv("COALPHA_DEFER_RECEIPTS", "1")
    invoked = []

    def incomplete(*args):
        invoked.append(True)
        return {}

    monkeypatch.setattr(llm, "call_http", incomplete)
    c = client_for(tmp_path)
    llm.receipt_policy(c)
    runner = make_search(tmp_path / "study", 1, c)
    with pytest.raises(IncompleteResponse):
        runner.ask(["lost"], "check")
    files = list((runner.out / "unavailable").glob("*.json"))
    assert len(files) == 1
    original = files[0].read_bytes()
    assert c.ledger.uncertainty() == {"unknown": 1}
    Ledger.reconcile_file(c.ledger.path, 0, mark="failed")
    runner.client = client_for(tmp_path)
    llm.receipt_policy(runner.client)
    with pytest.raises(IncompleteResponse):
        runner.ask(["lost"], "check")
    assert files[0].read_bytes() == original and len(invoked) == 1
