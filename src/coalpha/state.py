"""Private atomic artifacts and persistent spend accounting."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
import time


class Blocked(RuntimeError):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason
        super().__init__(f"{status}: {reason}")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        hasher = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
        return hasher.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, value):
    atomic(path, lambda temp: temp.write_text(canonical(value) + "\n", encoding="utf-8"))


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if digest(read(path)) != digest(value):
            raise ValueError(f"Frozen artifact changed: {path.name}")
    else:
        write(path, value)
    return digest(value)


@contextlib.contextmanager
def lock(path, *, wait=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Blocked("RUN_LOCKED", "Another process owns this run") from None
        yield


class Ledger:
    """Record each attempt and enforce shared caps when monetary limits are enabled."""

    def __init__(self, path, caps, *, explicit=(), unlimited=False):
        self.path, self.caps = Path(path), caps
        self.unlimited = unlimited
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600)
        with self.transaction() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY, bucket TEXT NOT NULL, key TEXT NOT NULL, reserved INTEGER NOT NULL,
                cost INTEGER, state TEXT NOT NULL, content TEXT, metadata TEXT
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS request_key ON requests(key)")
            conn.execute("CREATE TABLE IF NOT EXISTS limits (bucket TEXT PRIMARY KEY, cap INTEGER)")
            for bucket, cap in caps.items():
                conn.execute("""INSERT INTO limits VALUES (?,?) ON CONFLICT(bucket)
                             DO UPDATE SET cap=CASE WHEN ? THEN excluded.cap ELSE cap END""",
                             (bucket, cap, bucket in explicit))

    @contextlib.contextmanager
    def transaction(self):
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def uncertainty(self):
        with self.transaction() as conn:
            rows = conn.execute("SELECT state, COUNT(*) FROM requests WHERE state IN ('unknown','inflight') GROUP BY state")
            return dict(rows)

    def blocking_requests(self, scope=None):
        """An unlimited, bounded validation may start independently of earlier runs."""
        if not (self.unlimited and scope):
            return self.uncertainty()
        with self.transaction() as conn:
            return dict(conn.execute("""
                SELECT state, COUNT(*) FROM requests
                WHERE state IN ('unknown','inflight') AND json_extract(metadata,'$.validation_scope')=?
                GROUP BY state""", (scope,)))

    def scope_summary(self, scope):
        with self.transaction() as conn:
            requests = list(conn.execute(
                "SELECT state,cost FROM requests WHERE json_extract(metadata,'$.validation_scope')=?", (scope,)
            ))
        cost = None if any(cost is None for _, cost in requests) else sum(cost for _, cost in requests)
        return {"transport_attempts": len(requests), "successful_responses": sum(state == "done" for state, _ in requests),
                "amount_cny": None if cost is None else cost / 1_000_000}

    def start(self, bucket, key, amount, concurrency, max_attempts=3, *, require_reconciled=False,
              validation_scope=None, attempt_limit=20):
        with self.transaction() as conn:
            attempts = list(conn.execute(
                "SELECT state,content,metadata FROM requests WHERE key=? ORDER BY id DESC", (key,)
            ))
            if attempts:
                state, content, metadata = attempts[0]
                if state == "done":
                    return None, json.loads(content), json.loads(metadata)
                if state in {"inflight", "unknown"}:
                    raise Blocked("API_RECONCILIATION_REQUIRED", "Existing request has uncertain billing")
                if state == "failed":
                    raise Blocked("API_REQUEST_FAILED", "This request has exhausted its retries")
                if state == "rate_limited" and time.time() < json.loads(metadata)["retry_not_before"]:
                    raise Blocked("API_RATE_LIMITED", "The saved gateway cooldown is still active")
                since_cooldown = next((i for i, row in enumerate(attempts) if row[0] == "rate_limited"), len(attempts))
                if since_cooldown >= max_attempts:
                    raise Blocked("API_REQUEST_FAILED", "This request has exhausted its retries")
            active = conn.execute("SELECT count(*) FROM requests WHERE state='inflight'").fetchone()[0]
            if active >= concurrency:
                raise Blocked("API_CONCURRENCY", "All configured request slots are reserved")
            isolated = bool(self.unlimited and validation_scope and attempt_limit <= 20
                            and not validation_scope.startswith("formal:"))
            if require_reconciled and conn.execute("""
                    SELECT 1 FROM requests WHERE state='unknown'
                    AND (?=0 OR json_extract(metadata,'$.validation_scope')=?) LIMIT 1""",
                    (int(isolated), validation_scope)).fetchone():
                raise Blocked("API_RECONCILIATION_REQUIRED", "Reconcile pending gateway requests before further paid calls")
            if validation_scope and conn.execute("SELECT COUNT(*) FROM requests WHERE json_extract(metadata,'$.validation_scope')=?",
                                                 (validation_scope,)).fetchone()[0] >= attempt_limit:
                status = "LIVE_REQUEST_LIMIT" if attempt_limit == 20 else "FORMAL_REQUEST_LIMIT"
                raise Blocked(status, f"The configured scope has used its {attempt_limit} transport attempts")
            if not self.unlimited:
                if conn.execute("""SELECT 1 FROM requests WHERE cost IS NULL AND
                                   (state='done' OR (state IN ('inflight','unknown') AND reserved=0))
                                   LIMIT 1""").fetchone():
                    raise Blocked("API_RECONCILIATION_REQUIRED", "Reconcile unpriced calls before re-enabling caps")
                summary = dict(conn.execute(
                    "SELECT bucket,coalesce(sum(coalesce(cost,reserved)),0) FROM requests GROUP BY bucket"
                ))
                limits = dict(conn.execute("SELECT bucket,cap FROM limits"))
                if summary.get(bucket, 0) + amount > limits[bucket] or sum(summary.values()) + amount > limits["total"]:
                    raise Blocked("BUDGET_EXHAUSTED", "The next request would exceed the remaining budget")
            result = conn.execute(
                "INSERT INTO requests(bucket,key,reserved,state,metadata) VALUES(?,?,?,'inflight',?)",
                (bucket, key, amount, canonical({"validation_scope": validation_scope}))
            )
            return result.lastrowid, None, None

    def finish(self, request, state, cost, content=None, **metadata):
        with self.transaction() as conn:
            existing = conn.execute("SELECT metadata FROM requests WHERE id=? AND state='inflight'", (request,)).fetchone()
            if existing:
                tags = json.loads(existing[0] or "{}")
                conn.execute(
                    "UPDATE requests SET state=?,cost=?,content=?,metadata=? WHERE id=? AND state='inflight'",
                    (state, cost, canonical(content), canonical(tags | metadata), request)
                )

    def summary(self):
        with self.transaction() as conn:
            limits = dict(conn.execute("SELECT bucket,cap FROM limits"))
            rows = list(conn.execute("SELECT bucket,state,reserved,cost,metadata FROM requests"))
        result = {}
        for bucket in limits:
            selected = [row for row in rows if bucket == "total" or row[0] == bucket]
            accrued = sum(cost or 0 for _, _, _, cost, _ in selected)
            pending = {"inflight", "unknown"}
            reserved = sum(reserve for _, state, reserve, _, _ in selected if state in pending)
            unpriced = sum(state == "done" and cost is None for _, state, _, cost, _ in selected)
            unreserved = any(state in pending and reserve == 0 for _, state, reserve, _, _ in selected)
            usage = [json.loads(row[4] or "{}") for row in selected]
            result[bucket] = {
                "calls": len(selected), "cost_cny": None if unpriced else accrued / 1_000_000,
                "reserved_cny": reserved / 1_000_000,
                "remaining_cny": None if self.unlimited or unpriced or unreserved
                else (limits[bucket] - accrued - reserved) / 1_000_000,
                "unpriced_calls": unpriced, "local_cap_enabled": not self.unlimited,
                "input_tokens": sum(m.get("input_tokens", 0) for m in usage),
                "output_tokens": sum(m.get("output_tokens", 0) for m in usage),
                "elapsed_seconds": round(sum(m.get("elapsed_seconds", 0) for m in usage), 3),
                "states": {state: sum(r[1] == state for r in selected) for state in sorted({r[1] for r in selected})},
            }
        return result
