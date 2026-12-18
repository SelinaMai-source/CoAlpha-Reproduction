"""Bounded chat completion decoding. Only a complete provider receipt is accepted."""

import json
from http.client import IncompleteRead


class IncompleteReceipt(ValueError):
    pass


def chat_response(response, limit=16 * 1024 * 1024):
    try:
        raw = response.read(limit + 1)
    except IncompleteRead:
        raise IncompleteReceipt("partial_http_body") from None
    if len(raw) > limit:
        raise IncompleteReceipt("oversize_response")
    if raw.lstrip().startswith(b"{"):
        try:
            result = json.loads(raw)
        except (ValueError, UnicodeError):
            raise IncompleteReceipt("malformed_json") from None
        if "error" in result:
            raise IncompleteReceipt("provider_error_body")
        return result
    fields = {}
    finish = None
    done = False
    pieces = []
    reasoning = False
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith((b":", b"event:", b"id:", b"retry:")):
            continue
        if not line.startswith(b"data:") or done:
            raise IncompleteReceipt("unexpected_stream_content")
        item = line[5:].strip()
        if item == b"[DONE]":
            done = True
            continue
        try:
            part = json.loads(item)
        except (ValueError, UnicodeError):
            raise IncompleteReceipt("malformed_chunk") from None
        if not isinstance(part, dict) or "error" in part:
            raise IncompleteReceipt("provider_error_chunk")
        for k in ("id", "model", "system_fingerprint"):
            if part.get(k):
                if k in fields and fields[k] != part[k]:
                    raise IncompleteReceipt("inconsistent_identity")
                fields[k] = part[k]
        if part.get("usage"):
            fields["usage"] = part["usage"]
        for choice in part.get("choices", []):
            if choice.get("index", 0) != 0:
                raise IncompleteReceipt("unexpected_choice")
            delta = choice.get("delta", {})
            text = delta.get("content") or ""
            if not isinstance(text, str) or (finish and text):
                raise IncompleteReceipt("unexpected_delta")
            pieces.append(text)
            reasoning |= bool(delta.get("reasoning_content") or delta.get("reasoning"))
            if choice.get("finish_reason"):
                if finish and finish != choice["finish_reason"]:
                    raise IncompleteReceipt("conflicting_finish_reason")
                finish = choice["finish_reason"]
    if not done or not finish:
        raise IncompleteReceipt("missing_terminal_event")
    if not all(fields.get(k) for k in ("model", "id", "usage")):
        raise IncompleteReceipt("missing_usage_or_identity")
    return {
        **fields,
        "choices": [
            {
                "finish_reason": finish,
                "message": {"content": "".join(pieces), "reasoning": reasoning},
            }
        ],
    }
