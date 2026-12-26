"""Model-isolated accounting and exact response replay. No data leave the workspace."""

import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone

from coalpha import llm
from coalpha.contracts import source_hash
from coalpha.micro_panel import require
from coalpha.search import Search
from coalpha.state import Blocked, Ledger, digest, read
from studies.head_focus.mine import FLASH, PRO, allowed, conservative
from studies.intraday_pro.pace import Admission, capacity

from .panel import ROOT, WORK

LIMIT = 36
MODELS = (PRO, FLASH)


def scope(model):
    return "formal:panel:simple-head-01-" + model


def ledger_path(model):
    require(model in MODELS, "Unregistered provider")
    return WORK / model / "billing.sqlite3"


def states(model):
    path = ledger_path(model)
    if not path.exists():
        return []
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT key,state FROM requests").fetchall()
    require(
        not any(state in ("unknown", "inflight") for _, state in rows),
        "Unreconciled provider transport",
    )
    return rows


def used():
    return {m: len(states(m)) for m in MODELS}


def restored(model, receipt):
    key = receipt["request_hash"]
    with sqlite3.connect(f"file:{ledger_path(model)}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT metadata,content FROM requests WHERE key=? AND state='done'", (key,)
        ).fetchall()
    require(len(rows) == 1, "Ambiguous or absent exchange")
    meta, payload = map(json.loads, rows[0])
    require(
        meta["model"] == receipt["model_requested"] == receipt["model"] == model
        and receipt["response_id"] == meta["response_id"]
        and meta["request_hash"] == key
        and meta["validation_scope"] == scope(model)
        and source_hash(payload["text"]) == receipt["response_sha256"],
        "Receipt mismatch",
    )
    return payload, meta


class ReplaySearch(Search):
    def ask(self, label, prompt, **kwargs):
        path = self.request_dir / (
            digest([self.out.name, self.config["run_identity"], label]) + ".json"
        )
        if path.exists():
            receipt = read(path)
            require(
                receipt["step"] == label
                and receipt["task_hash"] == self.task_spec.hash
                and digest(prompt) == receipt["prompt_sha256"],
                "Modified prompt",
            )
            payload, meta = restored(self.config["model"], receipt)
            require(payload["complete"], "Incomplete exchange")
            return payload["text"], meta
        if self.client is None:
            raise Blocked("OFFLINE", "Cannot send an unsaved request")
        return super().ask(label, prompt, **kwargs)


def audit():
    accounting = {}
    for model in MODELS:
        attempts = states(model)
        linked = set()
        for path in sorted((WORK / model).glob("agents/*/requests/*.json")):
            receipt = read(path)
            restored(model, receipt)
            require(receipt["request_hash"] not in linked, "Repeated provider receipt")
            linked.add(receipt["request_hash"])
        require(
            linked == {key for key, status in attempts if status == "done"},
            "Incomplete provider accounting",
        )
        accounting[model] = dict(Counter(s for _, s in attempts))
    require(sum(used().values()) <= LIMIT, "Attempt budget exceeded")
    return accounting


class Meter(Admission):
    def check(self):
        cfg = self.client.config
        require(
            cfg.endpoint.startswith("https://") and cfg.model in MODELS, "Unexpected endpoint"
        )
        count = used()
        if sum(count.values()) >= LIMIT:
            raise Blocked("ATTEMPT_LIMIT", "Study attempt ceiling reached")
        usage = self.usage(cfg.endpoint, cfg.key, 75, "/usage")
        print(
            "Meter",
            cfg.model,
            usage["subscription"]["daily_usage_usd"],
            "of",
            usage["subscription"]["daily_limit_usd"],
            "latest",
            max((r["date"] for r in usage.get("daily_usage", [])), default=None),
            flush=True,
        )
        capacity(usage, cfg.model)
        day = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
        report = conservative(usage, day, count, WORK / "meter")
        if cfg.model == FLASH and allowed(report, PRO):
            raise Blocked("PRO_AVAILABLE", "Use the primary model first")
        self.remaining = min(allowed(report, cfg.model), LIMIT - sum(count.values()))
        if self.remaining < 1:
            raise Blocked("API_RATE_LIMITED", "No remaining allowance")


def live(model):
    env, _ = llm._env(ROOT / ".env.local")
    url = env["DEEPSEEK_BASE_URL"].rstrip("/")
    llm.validate_endpoint(url)
    require(
        url.startswith("https://") and env.get("COALPHA_UNLIMITED_API_BUDGET") == "1",
        "Authorized HTTPS subscription required",
    )
    ledger = Ledger(ledger_path(model), {"total": 0, "paper": 0}, unlimited=True)
    require(not ledger.blocking_requests(), "Unreconciled request")
    cfg = llm.APIConfig(
        url,
        model,
        env["DEEPSEEK_API_KEY"],
        timeout=180,
        concurrency=1,
        pricing=None,
        reasoning_effort="none",
        stream=True,
    )
    client = llm.Client(cfg, ledger, "paper")
    client.validation_scope = scope(model)
    client.attempt_limit = LIMIT - sum(n for m, n in used().items() if m != model)
    client.require_reconciled = True
    client.chat = Meter(client, llm.call_http)
    client.chat.check()
    return client
