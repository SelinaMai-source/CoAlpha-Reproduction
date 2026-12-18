import io
import json

import pytest
from coalpha.stream import IncompleteReceipt, chat_response


def body(data, done=True):
    return io.BytesIO(
        (
            ": heartbeat\n\n"
            + "".join("data: " + json.dumps(row) + "\n\n" for row in data)
            + ("data: [DONE]\n\n" if done else "")
        ).encode()
    )


def test_split_text_usage_and_identity():
    messages = [
        {
            "model": "fixture",
            "id": "test",
            "choices": [{"delta": {"content": "a", "reasoning_content": "hidden"}}],
        },
        {"id": "test", "choices": [{"delta": {"content": "b"}, "finish_reason": "stop"}]},
        {"id": "test", "choices": [], "usage": {"completion_tokens": 2, "prompt_tokens": 30}},
    ]
    doc = chat_response(body(messages))
    assert doc["choices"][0]["message"] == {"content": "ab", "reasoning": True}
    assert doc["usage"]["completion_tokens"] == 2
    assert chat_response(io.BytesIO(json.dumps(doc).encode())) == doc
    for bad in [
        body(messages[:-1]),
        body(messages, False),
        body(messages + [{"id": "wrong"}]),
        io.BytesIO(b"data: x"),
        io.BytesIO(b"<html>"),
        io.BytesIO(b'{"error":{}}'),
    ]:
        with pytest.raises(IncompleteReceipt):
            chat_response(bad)


def test_explicit_failed_transport_is_neither_rebilled_nor_accepted(tmp_path):
    from coalpha.search import IncompleteResponse
    from coalpha.state import Blocked, Ledger
    from test_review_and_cycles import FakeClient, make_search

    ledger = Ledger(tmp_path / "billing.db", {"paper": 1000, "total": 1000})
    first, *_ = ledger.start("paper", "lost", 2, 1)
    ledger.finish(first, "unknown", None)
    with pytest.raises(Blocked, match="API_RECONCILIATION_REQUIRED"):
        ledger.start("paper", "lost", 2, 1)
    assert Ledger.reconcile_file(ledger.path, 0, mark="failed")["updated"] == 1
    client = FakeClient()

    def tombstone(*args, **kwargs):
        return ledger.start("paper", "lost", 2, 1)

    client.chat = tombstone
    runner = make_search(tmp_path / "study", 1, client)
    for _ in range(2):
        with pytest.raises(IncompleteResponse):
            runner.ask(["lost"], "never accepted")
    assert len(list((runner.out / "unavailable").glob("*.json"))) == 1
    assert ledger.summary()["paper"]["calls"] == 1
    other, *_ = ledger.start("paper", "bad-request", 1, 1)
    ledger.finish(other, "failed", 0)
    with pytest.raises(Blocked, match="API_REQUEST_FAILED"):
        ledger.start("paper", "bad-request", 1, 1)
