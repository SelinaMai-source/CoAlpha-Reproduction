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


def deferred_limit(scope):
    """Only the registered minute study has a larger transport budget."""
    return 400 if scope in ("formal:panel:intraday-01", "formal:panel:intraday-02") else 300


class Ledger:
    """Record each attempt and enforce shared caps when monetary limits are enabled."""

    def __init__(self, path, caps, *, explicit=(), unlimited=False):
        self.path, self.caps = Path(path), caps
        self.unlimited = unlimited
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not self.path.exists():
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
              validation_scope=None, attempt_limit=20, pending_receipts=()):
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
                    # A cancelled transport can never produce evidence. On a
                    # search replay, skip that slot instead of billing it again.
                    has_audit = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reconciliation_audit'"
                    ).fetchone()
                    if has_audit and conn.execute(
                        "SELECT 1 FROM reconciliation_audit WHERE request_id=(SELECT max(id) "
                        "FROM requests WHERE key=?) AND previous_state='unknown' AND new_state='failed'",
                        (key,),
                    ).fetchone():
                        raise Blocked("API_RECONCILED_FAILED", "Archived transport has no verified model output")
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
            if require_reconciled:
                # A live client may witness an incomplete transport during this process.
                # Keep the original unknown state, amount and key. Only a different key
                # in the same bounded scope can proceed. Restarting loses this allowance.
                local = (self.unlimited and 1 <= attempt_limit <= deferred_limit(validation_scope) and validation_scope
                         and validation_scope.startswith(("formal:gf_light:", "formal:panel:")))
                uncertain = conn.execute("""
                    SELECT id,json_extract(metadata,'$.validation_scope') FROM requests WHERE state='unknown'
                    AND (?=0 OR json_extract(metadata,'$.validation_scope')=?)""",
                    (int(isolated), validation_scope))
                for idx, scope in uncertain:
                    if not (local and scope == validation_scope and idx in pending_receipts):
                        raise Blocked("API_RECONCILIATION_REQUIRED", "Reconcile pending gateway requests before further paid calls")
            if validation_scope and conn.execute("SELECT COUNT(*) FROM requests WHERE json_extract(metadata,'$.validation_scope')=?",
                                                 (validation_scope,)).fetchone()[0] >= attempt_limit:
                status = "LIVE_REQUEST_LIMIT" if attempt_limit == 20 else "FORMAL_REQUEST_LIMIT"
                raise Blocked(status, f"The configured scope has used its {attempt_limit} transport attempts")
            if not self.unlimited:
                if conn.execute("""SELECT 1 FROM requests WHERE cost IS NULL AND
                                   (state='done' OR (state IN ('inflight','unknown','failed') AND reserved=0))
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
                    (state, cost, canonical(content), canonical(tags | metadata | {"finished_at":time.time()}), request)
                )

    def summary(self):
        with self.transaction() as conn:
            limits = dict(conn.execute("SELECT bucket,cap FROM limits"))
            rows = list(
                conn.execute("SELECT bucket,state,reserved,cost,metadata FROM requests")
            )
        result = {}
        for bucket in limits:
            selected = [row for row in rows if bucket == "total" or row[0] == bucket]
            accrued = sum(cost or 0 for _, _, _, cost, _ in selected)
            pending = {"inflight", "unknown"}
            reserved = sum(
                reserve
                for _, state, reserve, cost, _ in selected
                if state in pending or (state == "failed" and cost is None)
            )
            unpriced = sum(
                state in {"done", "failed"} and cost is None
                for _, state, _, cost, _ in selected
            )
            unreserved = any(
                state in pending and reserve == 0 for _, state, reserve, _, _ in selected
            )
            usage = [json.loads(row[4] or "{}") for row in selected]
            result[bucket] = {
                "calls": len(selected),
                "cost_cny": None if unpriced else accrued / 1_000_000,
                "reserved_cny": reserved / 1_000_000,
                "remaining_cny": None
                if self.unlimited or unpriced or unreserved
                else (limits[bucket] - accrued - reserved) / 1_000_000,
                "unpriced_calls": unpriced,
                "local_cap_enabled": not self.unlimited,
                "input_tokens": sum(m.get("input_tokens", 0) for m in usage),
                "output_tokens": sum(m.get("output_tokens", 0) for m in usage),
                "elapsed_seconds": round(sum(m.get("elapsed_seconds", 0) for m in usage), 3),
                "states": {
                    state: sum(r[1] == state for r in selected)
                    for state in sorted({r[1] for r in selected})
                },
            }
        return result

    @staticmethod
    def reconcile_file(path, older_than_minutes, *, mark, dry_run=False):
        """Resolve transport state only. Retain evidence and any monetary reservation."""
        if mark != "failed" or type(older_than_minutes) is not int or older_than_minutes < 0:
            raise ValueError("Expected nonnegative age and explicit failed mark")
        path = Path(path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("Ledger must be a file")
        from contextlib import closing

        uri = path.as_uri() + ("?mode=ro" if dry_run else "?mode=rw")
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db, db:
            db.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            # Legacy requests lack row timestamps. The latest database/WAL
            # modification is a conservative upper bound on their finish time.
            legacy = max(
                f.stat().st_mtime for f in (path, Path(str(path) + "-wal")) if f.exists()
            )
            now = time.time()
            selected = []
            for i, metadata in db.execute(
                "SELECT id,metadata FROM requests WHERE state='unknown' ORDER BY id"
            ):
                fields = json.loads(metadata or "{}")
                finished = fields.get("finished_at", legacy)
                if finished <= now - older_than_minutes * 60:
                    selected.append(
                        (
                            i,
                            finished,
                            "finished_at" if "finished_at" in fields else "file_upper_bound",
                        )
                    )
            if not dry_run and selected:
                db.execute("""CREATE TABLE IF NOT EXISTS reconciliation_audit(
                    request_id INTEGER PRIMARY KEY, previous_state TEXT NOT NULL, new_state TEXT NOT NULL,
                    action_time REAL NOT NULL, older_than_minutes INTEGER NOT NULL, age_basis TEXT NOT NULL,
                    last_known_time REAL NOT NULL, operator_uid INTEGER NOT NULL, previous_metadata TEXT,
                    previous_reserved INTEGER NOT NULL, previous_cost INTEGER)""")
                for i, finished, basis in selected:
                    db.execute(
                        """INSERT INTO reconciliation_audit
                        SELECT id,state,?,?,?,?,?,?,metadata,reserved,cost FROM requests
                        WHERE id=? AND state='unknown'""",
                        (mark, now, older_than_minutes, basis, finished, os.getuid(), i),
                    )
                    db.execute(
                        "UPDATE requests SET state=? WHERE id=? AND state='unknown'", (mark, i)
                    )
        return {
            "status": "PREVIEW" if dry_run else "RECONCILED",
            "mark": mark,
            "eligible": len(selected),
            "updated": 0 if dry_run else len(selected),
            "request_ids": [x[0] for x in selected],
            "legacy_age_bounds": sum(x[2] == "file_upper_bound" for x in selected),
        }
