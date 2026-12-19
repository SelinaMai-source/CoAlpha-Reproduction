"""OpenAI-compatible chat requests with credential isolation and a CNY ledger."""
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING
from getpass import getpass
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .stream import IncompleteReceipt, chat_response
from .state import Blocked, Ledger, atomic, deferred_limit, digest

KEYS = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL")
SOURCES = (*KEYS, "DEEPSEEK_TIMEOUT", "DEEPSEEK_CONCURRENCY", "DEEPSEEK_INPUT_CNY_PER_M",
           "DEEPSEEK_CACHE_CNY_PER_M", "DEEPSEEK_OUTPUT_CNY_PER_M",
           "COALPHA_UNLIMITED_API_BUDGET", "DEEPSEEK_GENERATION_MAX_TOKENS", "DEEPSEEK_GENERATION_BATCH_SIZE",
           "DEEPSEEK_REASONING_EFFORT", "DEEPSEEK_STREAM",
           "DEEPSEEK_BACKUP_1_BASE_URL", "DEEPSEEK_BACKUP_2_BASE_URL",
           "COALPHA_TOTAL_BUDGET_CNY", "COALPHA_PAPER_BUDGET_CNY",
           "COALPHA_REFERENCE_BASE_URL", "COALPHA_REFERENCE_API_KEY", "COALPHA_REFERENCE_MODEL")
OFFICIAL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


def _env(path, extra_keys=()):
    path = Path(path)
    keys = (*SOURCES, *extra_keys)
    values = {}
    if path.exists():
        if path.stat().st_mode & 0o077:
            raise Blocked("BLOCKED_API", "Use a private .env.local with permissions 600")
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key in keys:
                values[key] = value.strip().strip("\"'")
    sources = {}
    for key in keys:
        if os.getenv(key):
            values[key] = os.environ[key]
            sources[key] = "process environment"
        elif values.get(key):
            sources[key] = str(path)
    return values, sources


def configure(path):
    previous, _ = _env(path)
    key = getpass("DeepSeek API key: ").strip()
    endpoint = input(f"OpenAI-compatible endpoint [{OFFICIAL}]: ").strip() or OFFICIAL
    model = input("Model [discover on authorized endpoint]: ").strip()
    if not key or any(c in key + endpoint + model for c in "\r\n"):
        raise ValueError("Invalid input")
    validate_endpoint(endpoint)
    retained = {k: v for k, v in previous.items() if k not in KEYS and k not in os.environ}
    retained.update(zip(KEYS, (key, endpoint, model), strict=True))
    atomic(path, lambda tmp: tmp.write_text("".join(f"{k}={v}\n" for k, v in retained.items())))
    return str(path)


def validate_endpoint(endpoint):
    url = urlsplit(endpoint)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise Blocked("BLOCKED_API", "Use an explicit HTTP(S) endpoint without URL credentials or query")
    if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise Blocked("BLOCKED_API", "Remote credentials require HTTPS")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


@dataclass(frozen=True)
class APIConfig:
    endpoint: str
    model: str
    key: str = field(repr=False)
    timeout: float = 120
    concurrency: int = 2
    pricing: tuple | None = (Decimal("2"), Decimal("0.04"), Decimal("8"))
    sources: dict = field(default_factory=dict)
    generation_max_tokens: int = 4096
    generation_batch_size: int = 6
    reasoning_effort: str | None = None
    stream: bool = False


def settings(root, role, *, discover=True, pricing_path=None, role_cap=None):
    if role != "paper" and role_cap is None:
        raise ValueError("A custom ledger role requires a local budget setting")
    values, sources = _env(Path(root) / ".env.local", (role_cap[0],) if role_cap else ())
    budgets, explicit = {}, set()
    caps = {"total": ("COALPHA_TOTAL_BUDGET_CNY", 200), "paper": ("COALPHA_PAPER_BUDGET_CNY", 180)}
    if role_cap:
        caps[role] = role_cap
    for bucket, (key, default) in caps.items():
        budgets[bucket] = int(Decimal(values.get(key, default)) * 1_000_000)
        if key in values:
            explicit.add(bucket)
        if budgets[bucket] < 0:
            raise ValueError(f"Negative budget for {bucket}")
    unlimited = values.get("COALPHA_UNLIMITED_API_BUDGET") == "1"
    ledger = Ledger(Path(root) / ".local/billing.sqlite3", budgets, explicit=explicit, unlimited=unlimited)
    if not values.get("DEEPSEEK_API_KEY") or not values.get("DEEPSEEK_BASE_URL"):
        raise Blocked("BLOCKED_API", "Populate DEEPSEEK_API_KEY and DEEPSEEK_BASE_URL locally")
    endpoint = values["DEEPSEEK_BASE_URL"].rstrip("/")
    validate_endpoint(endpoint)
    model = values.get("DEEPSEEK_MODEL")
    timeout = float(values.get("DEEPSEEK_TIMEOUT", "120"))
    concurrency = int(values.get("DEEPSEEK_CONCURRENCY", "2"))
    if not 1 <= concurrency <= 4 or not 0 < timeout <= 600:
        raise ValueError("API concurrency must be 1–4 and timeout within 600 seconds")
    generation_max_tokens = int(values.get("DEEPSEEK_GENERATION_MAX_TOKENS", "4096"))
    if not 512 <= generation_max_tokens <= 32768:
        raise ValueError("Generation limit must be 512–32768 tokens")
    generation_batch_size = int(values.get("DEEPSEEK_GENERATION_BATCH_SIZE", "6"))
    if not 1 <= generation_batch_size <= 6:
        raise ValueError("Generation batch size must be 1–6")
    reasoning_effort = values.get("DEEPSEEK_REASONING_EFFORT") or None
    if reasoning_effort not in {None, "none", "low", "high", "max"}:
        raise ValueError("Reasoning effort must be none, low, high or max")
    key = values["DEEPSEEK_API_KEY"]
    if not model:
        if not discover:
            raise Blocked("BLOCKED_API", "Model discovery is required")
        try:
            available = call_http(endpoint, key, timeout, "/models")
            ids = {m["id"] for m in available["data"]}
        except (HTTPError, URLError, TimeoutError, ConnectionError, ValueError, KeyError, TypeError):
            raise Blocked("BLOCKED_API", "Model discovery did not return a valid model list") from None
        if DEFAULT_MODEL not in ids:
            raise Blocked("BLOCKED_API", "Set an available model explicitly")
        model = DEFAULT_MODEL
        sources["DEEPSEEK_MODEL"] = "authorized model discovery"
    if pricing_path:
        from .state import read

        price = tuple(Decimal(str(value)) for value in read(pricing_path)["peak_cny_per_million"])
    elif endpoint.removesuffix("/v1") == OFFICIAL and model == DEFAULT_MODEL:
        price = (Decimal("2"), Decimal("0.04"), Decimal("8"))
    else:
        names = ("DEEPSEEK_INPUT_CNY_PER_M", "DEEPSEEK_CACHE_CNY_PER_M", "DEEPSEEK_OUTPUT_CNY_PER_M")
        if all(values.get(name) for name in names):
            price = tuple(Decimal(values[name]) for name in names)
        elif unlimited:
            price = None
        else:
            raise Blocked("BLOCKED_API_PRICING", "Configure the verified CNY price for this endpoint and model")
    if price is not None and (len(price) != 3 or any(not n.is_finite() or n < 0 for n in price)
                              or price[1] > price[0]):
        raise ValueError("Invalid pricing")
    return Client(APIConfig(endpoint, model, key, timeout, concurrency, price, sources,
                            generation_max_tokens, generation_batch_size, reasoning_effort, values.get("DEEPSEEK_STREAM")=="1"),
                  ledger, role)


def reference_settings(root):
    values, sources = _env(Path(root) / ".env.local")
    endpoint = values.get("COALPHA_REFERENCE_BASE_URL", "").rstrip("/")
    if not endpoint:
        raise Blocked("BLOCKED_MODEL", "Configure an authorized local gpt-oss-120b runtime")
    validate_endpoint(endpoint)
    if urlsplit(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise Blocked("BLOCKED_MODEL", "Reference profile expects a local model service")
    model = values.get("COALPHA_REFERENCE_MODEL") or "gpt-oss-120b"
    if "gpt-oss-120b" not in model.lower():
        raise Blocked("BLOCKED_MODEL", "Reference profile requires gpt-oss-120b")
    key = values.get("COALPHA_REFERENCE_API_KEY") or "local-runtime-no-key"
    try:
        listing = call_http(endpoint, key, 15, "/models")
        if model not in {item["id"] for item in listing["data"]}:
            raise ValueError("Reference model unavailable")
    except (OSError, ValueError, KeyError, TypeError):
        raise Blocked("BLOCKED_MODEL", "Local reference endpoint did not list the requested model") from None
    limits = {"total": 200_000_000, "paper": 180_000_000}
    ledger = Ledger(Path(root) / ".local/reference-calls.sqlite3", limits)
    return Client(APIConfig(endpoint, model, key, pricing=(Decimal(0),) * 3,
                            sources={k: v for k, v in sources.items() if k.startswith("COALPHA_REFERENCE_")}),
                  ledger, "paper")


def call_http(endpoint, key, timeout, route, payload=None):
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    streaming = bool(payload and payload.get("stream"))
    request = Request(endpoint + route, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "text/event-stream" if streaming else "application/json",
    })
    with build_opener(NoRedirect()).open(request, timeout=timeout) as response:
        if route=="/chat/completions":
            return chat_response(response)
        raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("Oversize API response")
        return json.loads(raw)


def _cost(pricing, uncached, cached, output):
    return int(sum(p * n for p, n in zip(pricing, (uncached, cached, output), strict=True))
               .to_integral_value(rounding=ROUND_CEILING))


class Client:
    def __init__(self, config, ledger, role):
        self.config, self.ledger, self.role = config, ledger, role
        self.require_reconciled = False
        self.validation_scope = None
        self.attempt_limit = 20
        self.defer_receipts = False
        self._pending = set()
        self._consecutive_missing = 0

    def _unavailable(self, request):
        if self.defer_receipts:
            self._pending.add(request)
            self._consecutive_missing += 1
            if self._consecutive_missing >= 3:
                self.defer_receipts = False
                raise Blocked("API_RECONCILIATION_REQUIRED", "Three consecutive unverified replies") from None
            raise Blocked("API_RECEIPT_PENDING", "No verified reply for this slot") from None

    def gateway_usage_hint(self):
        """Report third-party account hints without deciding whether chat can run."""
        cfg = self.config
        try:
            report = call_http(cfg.endpoint, cfg.key, min(cfg.timeout, 15), "/usage")
            available = report.get("remaining")
            if report.get("isValid") is False:
                return {"status": "USAGE_REPORTS_INVALID_KEY"}
            if isinstance(available, (int, float)) and not isinstance(available, bool):
                return {"status": "USAGE_REPORTS_POSITIVE" if available > 0 else "USAGE_REPORTS_NONPOSITIVE"}
        except (OSError, AttributeError, TypeError, ValueError):
            pass
        return {"status": "GATEWAY_USAGE_UNVERIFIED"}

    def chat(self, system, prompt, identity, *, temperature=0.8, max_tokens=4096, thinking=False, json_mode=False):
        cfg = self.config
        if self.validation_scope:
            max_tokens = min(max_tokens, 4096)
        body = {"model": cfg.model, "messages": [{"role": "system", "content": system},
                                                {"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": cfg.stream}
        if cfg.stream:
            body["stream_options"]={"include_usage":True}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if cfg.reasoning_effort is not None:
            thinking = cfg.reasoning_effort != "none"
            body["reasoning_effort"] = cfg.reasoning_effort
        if cfg.endpoint.removesuffix("/v1") == OFFICIAL or cfg.model.startswith("deepseek"):
            body["thinking"] = {"type": "enabled" if thinking else "disabled"}
        if not thinking:
            body["temperature"] = temperature
        request_key = digest([self.role, cfg.endpoint, identity, body])
        # UTF-8 byte count is conservative for ordinary byte-level tokenizers.
        in_cap = len(json.dumps(body, ensure_ascii=False).encode()) + 256
        reservation = _cost(cfg.pricing, in_cap, 0, max_tokens) if cfg.pricing is not None else 0
        for attempt in range(3):
            request, content, meta = self.ledger.start(
                self.role, request_key, reservation, cfg.concurrency, require_reconciled=self.require_reconciled,
                validation_scope=self.validation_scope, attempt_limit=self.attempt_limit,
                pending_receipts=self._pending if self.defer_receipts else ())
            if request is None:
                return content, meta | {"cached": True}
            start = time.monotonic()
            try:
                reply = call_http(cfg.endpoint, cfg.key, cfg.timeout, "/chat/completions", body)
                usage = reply["usage"]
                count = int(usage["prompt_tokens"])
                output = int(usage["completion_tokens"])
                details = usage.get("prompt_tokens_details") or {}
                cached = int(usage.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0)) or 0)
                if min(count, output, cached) < 0 or cached > count:
                    raise ValueError("Invalid token count")
                choice = (reply.get("choices") or [{}])[0]
                message = choice.get("message", {})
                text = message.get("content") or ""
                reason = choice.get("finish_reason")
                if not isinstance(text, str) or cfg.key in text:
                    text, reason = "", "REDACTED_OR_INVALID"
                meta = {"model": reply.get("model"), "response_id": reply.get("id"),
                        "fingerprint": reply.get("system_fingerprint"), "finish_reason": reason,
                        "input_tokens": count, "cached_input_tokens": cached, "output_tokens": output,
                        "reasoning_present": bool(message.get("reasoning_content") or message.get("reasoning")),
                        "elapsed_seconds": time.monotonic() - start, "request_hash": request_key}
                payload = {"text": text, "complete": bool(text.strip()) and reason == "stop"}
                cost = _cost(cfg.pricing, count - cached, cached, output) if cfg.pricing is not None else None
                self.ledger.finish(request, "done", cost, payload, **meta)
                self._consecutive_missing = 0
                return payload, meta
            except HTTPError as error:
                gateway_class = classify_http_error(error)
                if error.code == 429:
                    retry_after = error.headers.get("Retry-After", "") if error.headers else ""
                    wait = int(retry_after) if retry_after.isdecimal() and len(retry_after) <= 7 else 0
                    delay = max(wait, 2 ** attempt)
                    terminal = attempt == 2 or delay > 15
                    self.ledger.finish(request, "rate_limited" if terminal else "rejected", 0, http_status=429,
                                       gateway_class=gateway_class,
                                       retry_after_seconds=wait or None,
                                       retry_not_before=time.time() + (wait or 60) if terminal else None,
                                       elapsed_seconds=time.monotonic() - start)
                    if not terminal:
                        time.sleep(delay)
                        continue
                    raise Blocked("API_RATE_LIMITED", f"Chat endpoint returned HTTP 429 ({gateway_class})"
                                  + (f"; retry after {wait} seconds" if wait else "")) from None
                known_rejection = error.code in {400, 401, 402, 403, 404, 422, 429}
                self.ledger.finish(request, "failed" if known_rejection else "unknown",
                                   0 if known_rejection else None, http_status=error.code,
                                   gateway_class=gateway_class,
                                   elapsed_seconds=time.monotonic() - start)
                if 500 <= error.code < 600:
                    self._unavailable(request)
                raise Blocked("BLOCKED_MODEL" if error.code == 404 else "BLOCKED_API",
                              f"Chat endpoint returned HTTP {error.code} ({gateway_class})") from None
            except (TimeoutError, URLError) as error:
                timeout = isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)
                status = "API_TIMEOUT_UNCERTAIN" if timeout else "API_TRANSPORT_UNCERTAIN"
                self.ledger.finish(request, "unknown", None, transport_status=status,
                                   elapsed_seconds=time.monotonic() - start)
                self._unavailable(request)
                raise Blocked(status, "Transport ended before a verifiable provider receipt") from None
            except IncompleteReceipt as error:
                self.ledger.finish(request, "unknown", None, transport_status="API_RECEIPT_INVALID",
                                   detail=str(error), elapsed_seconds=time.monotonic()-start)
                self._unavailable(request)
                raise Blocked("API_RECONCILIATION_REQUIRED","Unverified chat response: "+str(error)) from None
            except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as error:
                self.ledger.finish(request, "unknown", None, transport_status="API_RECEIPT_INVALID", detail=type(error).__name__,
                                   elapsed_seconds=time.monotonic() - start)
                self._unavailable(request)
                raise Blocked("API_RECONCILIATION_REQUIRED", "No verifiable response or billing metadata") from None
        raise Blocked("BLOCKED_API", "Chat retries exhausted")


def classify_http_error(error):
    """Save a fixed diagnostic label without storing provider error text."""
    try:
        details = error.read(4096).decode("utf-8", errors="replace").lower()
    except OSError:
        return "unclassified"
    if any(term in details for term in ("insufficient", "balance", "quota", "额度", "余额")):
        return "quota_or_balance"
    if any(term in details for term in ("no available", "no healthy", "no upstream", "无可用")):
        return "no_upstream_capacity"
    if "timeout" in details or "timed out" in details or "超时" in details:
        return "upstream_timeout"
    return "upstream_error" if error.code >= 500 else "request_rejected"

def receipt_policy(client):
    """Explicit per-process opt-in for a capped, unlimited-price exploratory run."""
    if os.getenv("COALPHA_DEFER_RECEIPTS") != "1":
        return "halt"
    if (not client.require_reconciled or not client.ledger.unlimited
            or not 1 <= client.attempt_limit <= deferred_limit(client.validation_scope)
            or not (client.validation_scope or "").startswith(("formal:panel:", "formal:gf_light:"))):
        raise ValueError("Deferred receipts require a bounded exploratory search with unlimited monetary authorization")
    if client.ledger.uncertainty():
        raise Blocked("API_RECONCILIATION_REQUIRED", "Resolve existing uncertainty before a fresh live session")
    client.defer_receipts = True
    return "retain_unknown_skip_slot"
