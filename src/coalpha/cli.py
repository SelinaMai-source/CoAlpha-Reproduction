"""Local command-line interface for factor mining and paper comparison."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

import pandas as pd

from . import archive
from .data import coverage
from .factor import Factor, Sandbox
from .llm import Ledger, call_http, configure, settings
from .paper import evaluate, prepare, run_matrix, search_paper
from .state import Blocked, atomic, read, write
from .validation import live_validate

PROFILES = ("paper_reference", "deepseek_reproduction", "gf_light")


def root_path(path):
    root = Path(path).expanduser().resolve()
    if not (root / "configs/profiles.json").exists():
        raise ValueError("Point --root to the CoAlpha checkout")
    return root


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value) or ".." in value:
        raise argparse.ArgumentTypeError("Use a path-free run identifier")
    return value


def doctor(root, probe_api=False, gateway_usage=False):
    import importlib.metadata as md
    import subprocess

    python = root / ".local/qlib-env/bin/python"
    info = {
        "root": str(root),
        "python": sys.version.split()[0],
        "package_versions": {
            name: md.version(name)
            for name in (
                "numpy",
                "pandas",
                "pyarrow",
                "scipy",
                "scikit-learn",
                "lightgbm",
                "TA-Lib",
            )
        },
        "qlib_environment": python.exists(),
        "datasets": sorted(
            str(p.relative_to(root)) for p in (root / ".local/data").glob("*/*/manifest.json")
        ),
    }
    try:
        info["sandbox"] = Sandbox(root).probe()
    except Blocked as error:
        info["sandbox"] = error.status
    info["budget"] = Ledger(
        root / ".local/billing.sqlite3", {"total": 200_000_000, "paper": 180_000_000}
    ).summary()
    command = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    info["independent_repository"] = (
        command.returncode == 0 and Path(command.stdout.strip()).resolve() == root
    )
    try:
        client = settings(root, "paper", discover=probe_api)
        info["deepseek"] = {
            "status": "CONFIGURED",
            "model": client.config.model,
            "configuration_source": client.config.sources,
        }
        if probe_api:
            payload, meta = client.chat(
                "Return only the requested code-free text.",
                "Reply with OK.",
                ["doctor", uuid4().hex],
                temperature=0.1,
                max_tokens=128,
            )
            passed = payload["complete"] and payload["text"].strip() == "OK"
            info["deepseek"] |= {
                "status": "VERIFIED" if passed else "INVALID_RESPONSE",
                "metadata": meta,
            }
        info["budget"] = client.ledger.summary()
        if gateway_usage:
            cfg = client.config
            try:
                reply = call_http(cfg.endpoint, cfg.key, cfg.timeout, "/usage")
                total = reply["usage"]["total"]
                cost, unit, requests = (
                    Decimal(str(total["actual_cost"])),
                    reply["unit"],
                    int(total["requests"]),
                )
                if (
                    not cost.is_finite()
                    or cost < 0
                    or requests < 0
                    or not re.fullmatch(r"[A-Z]{3}", unit)
                ):
                    raise ValueError("Invalid gateway usage")
                info["gateway_usage"] = {
                    "status": "OBSERVED",
                    "scope": "key_cumulative",
                    "requests": requests,
                    "actual_cost": str(cost),
                    "unit": unit,
                    "observed_utc": datetime.now(timezone.utc).isoformat(),
                }
            except (OSError, KeyError, ValueError, TypeError, InvalidOperation):
                info["gateway_usage"] = {"status": "UNAVAILABLE"}
    except Blocked as error:
        info["deepseek"] = {"status": error.status, "reason": error.reason}
    write(root / ".local/doctor.json", info)
    return info


def compute(root, frozen, inputs, output):
    rules = read(frozen)
    if isinstance(rules, dict):
        rules = [rules]
    data = pd.read_parquet(inputs)
    runner = Sandbox(root)
    runner.probe()
    items = {}
    for rule in rules:
        spec = Factor.from_dict(rule)
        if spec.ast_hash != rule.get("ast_hash"):
            raise ValueError("Frozen source does not match its AST hash")
        first = runner.compute(spec, data)
        factor_id = identifier(rule["factor_id"])
        destination = output / f"{factor_id}.parquet"
        first["value"] *= rule["direction"]
        atomic(destination, lambda temp: first.to_parquet(temp, index=False))
        items[factor_id] = str(destination)
    return items


def monitor(path, history=None, labels=None, trades=None):
    values = pd.read_parquet(path)
    keys = ["date", "instrument_id"] if "instrument_id" in values else ["date"]
    result = {
        "coverage": coverage(values, keys=keys),
        "yearly": {
            str(k): coverage(v, keys=keys) for k, v in values.groupby(values.date.dt.year)
        },
    }
    if history:
        before = pd.read_parquet(history).value.dropna()
        now = values.value.dropna()
        from scipy.stats import ks_2samp

        result["drift_ks"] = (
            float(ks_2samp(before, now).statistic) if len(before) and len(now) else None
        )
    if labels:
        known = pd.read_parquet(labels)
        asof = pd.Timestamp.utcnow().tz_localize(None)
        known = known.loc[known.matured_at.lt(asof)].dropna(subset=["target"])
        joined = values.merge(known, on=keys, validate="one_to_one").dropna(subset=["value"])
        result["mature_labels"] = {
            "dates": int(joined.date.nunique()),
            "rows": len(joined),
            "spearman": float(joined.value.corr(joined.target, method="spearman"))
            if joined.value.nunique() > 1 and joined.target.nunique() > 1
            else None,
        }
    if trades:
        fills = pd.read_parquet(trades)
        result["trades"] = {
            "rows": len(fills),
            "actual_exits": int(fills.actual_exit_date.notna().sum()),
        }
    return result


def report(root, profile):
    scope = root / ".local/runs" / profile
    return {
        str(path.relative_to(scope)): read(path)
        for path in sorted(scope.rglob("*.json"))
        if path.name in {"status.json", "matrix_status.json", "metrics.json"}
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("configure-llm")
    sub.add_parser("readiness", help="Offline inventory of model, datasets and matrix scope")
    replay = sub.add_parser(
        "replay-reviewed", help="Partial diagnostic using the pinned archive evidence"
    )
    replay.add_argument("--archive", type=Path, required=True)
    replay.add_argument("--model", choices=("Ridge", "LightGBM"), default="LightGBM")
    replay.add_argument("--run-id", type=identifier, required=True)
    ledger = sub.add_parser("ledger").add_subparsers(dest="ledger_action", required=True)
    reconcile = ledger.add_parser("reconcile", help="Explicitly resolve old unknown transports")
    reconcile.add_argument("--older-than-minutes", type=int, required=True)
    reconcile.add_argument("--mark", choices=["failed"], required=True)
    reconcile.add_argument("--dry-run", action="store_true")
    panel = sub.add_parser("mine-panel", help="Mine an independent keyed Parquet panel")
    panel.add_argument("--inputs", "--panel", dest="inputs", type=Path, required=True)
    panel.add_argument("--schema", type=Path, required=True)
    panel.add_argument("--run-id", type=identifier, required=True)
    panel.add_argument("--max-attempts", type=int)
    panel.add_argument("--no-llm-review", action="store_true")
    panel.add_argument("--check-only", action="store_true")
    panel.add_argument("--export-values", action="store_true")
    diagnostic = sub.add_parser("doctor")
    diagnostic.add_argument("--probe-api", action="store_true")
    diagnostic.add_argument("--gateway-usage", action="store_true")
    live = sub.add_parser("validate-live")
    live.add_argument("--run-id", required=True, type=identifier)
    live.add_argument("--dataset", default="CSI300")
    live.add_argument("--horizon", type=int, choices=(10, 30), default=10)
    live.add_argument("--parent-run-id", type=identifier)
    for name in ("prepare-data", "update-data"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--profile", choices=PROFILES[:2], required=True)
        cmd.add_argument("--dataset", required=True)
        cmd.add_argument("--provider", type=Path, required=True)
        cmd.add_argument("--source", required=True)
        cmd.add_argument("--exact", action="store_true")
        if name == "update-data":
            cmd.add_argument("--through")
    for name in ("reproduce", "mine", "evaluate", "resume"):
        cmd = sub.add_parser(name)
        cmd.add_argument(
            "--profile",
            choices=PROFILES if name in ("mine", "evaluate") else PROFILES[:2],
            required=True,
        )
        if name == "mine":
            cmd.add_argument("--max-attempts", type=int)
            cmd.add_argument("--no-llm-review", action="store_true")
        cmd.add_argument("--run-id", type=identifier, required=True)
        cmd.add_argument("--dataset", default="CSI300")
        cmd.add_argument("--horizon", type=int, choices=(10, 30), default=10)
        if name in ("reproduce", "resume", "mine"):
            cmd.add_argument("--parent-run-id", type=identifier)
        if name in ("reproduce", "resume"):
            cmd.add_argument("--experiment", default="all")
        if name == "evaluate":
            cmd.add_argument("--model", choices=("LightGBM", "Ridge"), default="LightGBM")
            cmd.add_argument("--allow-partial", action="store_true")
    for name in ("verify-archive", "compute-archive"):
        arc = sub.add_parser(name)
        arc.add_argument("--archive", type=Path, required=True)
        if name == "compute-archive":
            arc.add_argument("--factor-id", type=identifier, required=True)
            arc.add_argument("--inputs", type=Path, required=True)
            arc.add_argument("--output", type=Path, required=True)
            arc.add_argument("--diagnostic", action="store_true")
    examples = sub.add_parser("replay-paper-examples")
    examples.add_argument("--profile", choices=PROFILES[:2], default="deepseek_reproduction")
    examples.add_argument("--dataset", default="CSI300")
    examples.add_argument("--output", type=Path, required=True)
    cmd = sub.add_parser("compute-frozen")
    cmd.add_argument("--frozen", type=Path, required=True)
    cmd.add_argument("--inputs", type=Path, required=True)
    cmd.add_argument("--output", type=Path, required=True)
    cmd = sub.add_parser("monitor")
    cmd.add_argument("--values", type=Path, required=True)
    cmd.add_argument("--history", type=Path)
    cmd.add_argument("--labels", type=Path)
    cmd.add_argument("--trades", type=Path)
    sub.add_parser("report").add_argument("--profile", choices=PROFILES, required=True)
    args = parser.parse_args(argv)
    try:
        root = root_path(args.root)
        name = args.command
        if name == "ledger":
            result = Ledger.reconcile_file(
                root / ".local/billing.sqlite3",
                args.older_than_minutes,
                mark=args.mark,
                dry_run=args.dry_run,
            )
        elif name == "mine-panel":
            from .panel_mining import mine_panel

            result = mine_panel(
                root,
                args.inputs,
                args.schema,
                args.run_id,
                max_attempts=args.max_attempts,
                no_review=args.no_llm_review,
                check_only=args.check_only,
                export_values=args.export_values,
            )
        elif name == "doctor":
            result = doctor(root, args.probe_api, args.gateway_usage)
        elif name == "readiness":
            from .readiness import inspect

            result = inspect(root)
        elif name == "replay-reviewed":
            result = evaluate(
                root,
                "deepseek_reproduction",
                "CSI300",
                10,
                args.run_id,
                args.model,
                allow_partial=True,
                parent_archive=args.archive,
            )
        elif name == "validate-live":
            result = live_validate(
                root, args.run_id, args.dataset, args.horizon, args.parent_run_id
            )
        elif name == "configure-llm":
            result = {"configuration": configure(root / ".env.local")}
        elif name in {"prepare-data", "update-data"}:
            result = prepare(
                root,
                args.profile,
                args.dataset,
                args.provider.resolve(),
                source=args.source,
                exact=args.exact,
                update=name == "update-data",
                through=getattr(args, "through", None),
            )
        elif name in {"reproduce", "resume"}:
            result = run_matrix(
                root,
                args.profile,
                args.experiment,
                args.run_id,
                parent_run_id=args.parent_run_id,
            )
        elif name == "mine":
            tuning = {}
            if args.max_attempts is not None:
                tuning["max_transport_attempts"] = args.max_attempts
            if args.no_llm_review:
                tuning["enable_llm_review"] = False
            found, state = search_paper(
                root,
                args.profile,
                args.dataset,
                args.horizon,
                args.run_id,
                tuning,
                parent_run_id=args.parent_run_id,
            )
            result = {"status": state, "candidates": len(found)}
        elif name == "evaluate":
            result = evaluate(
                root,
                args.profile,
                args.dataset,
                args.horizon,
                args.run_id,
                args.model,
                allow_partial=args.allow_partial,
            )
        elif name in {"verify-archive", "compute-archive"}:
            manifest, rows = archive.load(args.archive)
            result = archive.describe(root, manifest, rows)
            if name == "compute-archive":
                result |= archive.compute_one(
                    root,
                    manifest,
                    rows,
                    args.factor_id,
                    args.inputs,
                    args.output,
                    diagnostic=args.diagnostic,
                )
        elif name == "replay-paper-examples":
            from .paper_examples import run

            result = run(root, args.profile, args.dataset, args.output)
        elif name == "compute-frozen":
            result = compute(root, args.frozen, args.inputs, args.output)
        elif name == "monitor":
            result = monitor(args.values, args.history, args.labels, args.trades)
        else:
            result = report(root, args.profile)
    except Blocked as error:
        print(json.dumps({"status": error.status, "reason": error.reason}, ensure_ascii=False))
        return 2
    except (ValueError, FileNotFoundError) as error:
        print(json.dumps({"status": "INVALID_INPUT", "reason": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    if name in {"reproduce", "resume"}:
        return (
            0
            if result and all(row.get("status") == "COMPLETE" for row in result.values())
            else 2
        )
    if name == "mine-panel" and result["status"] not in {"PANEL_VALIDATED", "COMPLETE"}:
        return 2
    if name == "mine" and state != "COMPLETE":
        return 2
    if name in {"evaluate", "replay-reviewed"} and result["measured"].get("account_status"):
        return 2
    if name == "validate-live" and result["status"] != "MINIMAL_LIVE_VALIDATION_COMPLETE":
        return 2
    return 0
