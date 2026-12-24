"""Admission check before reserving any work on the Pro gateway."""

from math import isfinite
import threading
import time

from coalpha.state import Blocked


def capacity(report, model):
    """Estimate available calls conservatively from this gateway's own counters."""
    if report.get("isValid") is not True or str(report.get("unit")).upper() != "USD":
        raise Blocked("BLOCKED_API", "Cannot verify the gateway meter")
    plan = report.get("subscription") or {}
    if not isinstance(plan, dict):
        raise Blocked("BLOCKED_API", "Invalid subscription counters")
    room = []
    for window in ("daily", "weekly", "monthly"):
        cap = plan.get(window + "_limit_usd")
        used = plan.get(window + "_usage_usd")
        if cap is None and used is None:
            continue
        if not all(type(x) in (float, int) and isfinite(x) and x >= 0 for x in (cap, used)):
            raise Blocked("BLOCKED_API", "Incomplete subscription counters")
        if used >= cap:
            raise Blocked("API_RATE_LIMITED", window + " gateway limit reached")
        room.append(cap - used)
    if not room:
        raise Blocked("BLOCKED_API", "Meter limits not reported")
    for entry in report.get("model_stats", []):
        if entry.get("model") == model and entry.get("requests", 0) > 0:
            price = entry.get("actual_cost", 0) / entry["requests"]
            if isfinite(price) and price > 0:
                return min(8, int(min(room) // price))
    return 1


class Admission:
    """Serialize admission and stop waiting workers before a new ledger reservation."""

    def __init__(self, client, usage):
        self.client = client
        self.chat = client.chat
        self.usage = usage
        self.remaining = 0
        self.gate = threading.Lock()
        self.stopped = False
        self.last = 0

    def check(self):
        cfg = self.client.config
        if not cfg.endpoint.startswith("https://") or cfg.model != "deepseek-v4-pro":
            raise Blocked("BLOCKED_MODEL", "Require HTTPS and exact Pro ID")
        self.remaining = capacity(self.usage(cfg.endpoint, cfg.key, 15, "/usage"), cfg.model)
        if self.remaining < 1:
            raise Blocked("API_RATE_LIMITED", "Insufficient room for another Pro call")

    def __call__(self, *args, **kwargs):
        with self.gate:
            if self.stopped:
                raise Blocked("API_RATE_LIMITED", "Study paused")
            try:
                if not self.remaining:
                    self.check()
                time.sleep(max(0, self.last + 3.5 - time.monotonic()))
                self.last = time.monotonic()
                self.remaining -= 1
                payload, meta = self.chat(*args, **kwargs)
                if meta.get("model") != self.client.config.model:
                    raise Blocked("BLOCKED_MODEL", "Unexpected response model")
                return payload, meta
            except Exception:
                self.stopped = True
                raise
