"""Inspect reservations and reconcile a provider-confirmed request without exposing its payload."""
import argparse
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--confirmed-unbilled", action="store_true")
    group.add_argument("--confirmed-charge-cny", type=Decimal)
    parser.add_argument("--confirm-run-stopped", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / ".local/billing.sqlite3"
    if not file.is_file():
        parser.error("Billing ledger is absent")
    with sqlite3.connect(file, timeout=30) as ledger:
        ledger.execute("BEGIN IMMEDIATE")
        if args.request is None:
            rows = ledger.execute("""SELECT id,bucket,state,reserved,cost FROM requests
                                   WHERE state IN ('inflight','unknown','failed')
                                      OR (state='done' AND cost IS NULL) ORDER BY id""")
            for request, bucket, state, reserved, cost in rows:
                print(json.dumps({"request": request, "bucket": bucket, "state": state,
                                  "reserved_cny": reserved / 1_000_000,
                                  "recorded_cny": cost / 1_000_000 if cost is not None else None}))
            return
        if not args.confirm_run_stopped or not (args.confirmed_unbilled or args.confirmed_charge_cny is not None):
            parser.error("Stop the run before reconciling and supply the confirmed provider charge")
        row = ledger.execute("SELECT state,metadata,cost FROM requests WHERE id=?", (args.request,)).fetchone()
        if row is None or row[0] not in {"unknown", "inflight", "failed", "done"}:
            parser.error("The request is absent or already reconciled")
        if row[2] not in {None, 0} or (row[0] == "done" and row[2] is not None):
            parser.error("The charge was already confirmed")
        meta = json.loads(row[1] or "{}")
        charge = Decimal(0) if args.confirmed_unbilled else args.confirmed_charge_cny
        if not charge.is_finite() or charge < 0:
            parser.error("Charge must be a finite nonnegative CNY amount")
        micros = int((charge * 1_000_000).to_integral_value(rounding=ROUND_CEILING))
        state = "done" if row[0] == "done" else "rejected" if args.confirmed_unbilled else "failed"
        meta.update({"reconciled": True, "reconciled_cost_cny": micros / 1_000_000})
        ledger.execute("UPDATE requests SET state=?,cost=?,metadata=? WHERE id=?",
                       (state, micros, json.dumps(meta), args.request))
        print(json.dumps({"request": args.request, "state": state, "recorded_cny": micros / 1_000_000}))


if __name__ == "__main__":
    main()
