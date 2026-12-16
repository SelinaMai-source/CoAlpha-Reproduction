"""Bounded engineering live validation and a sanitized preflight receipt."""

from datetime import datetime, timezone

from .llm import settings
from .paper import evaluate, search_paper
from .state import Blocked, digest, read, write


def live_validate(root, run_id, dataset, horizon, parent_run_id=None):
    profile = "deepseek_reproduction"
    out = root / ".local/runs" / profile / run_id
    evidence = {
        "classification": "MINIMAL_LIVE_VALIDATION",
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "parent_run_id": parent_run_id,
        "attempt_cap": 20,
        "max_tokens_per_request": 4096,
        "amount_cny": None,
        "transport_attempts": 0,
        "successful_responses": 0,
        "candidates": 0,
    }
    prior = out.parent / (parent_run_id or run_id) / "live_validation.json"
    scope = run_id
    if parent_run_id and prior.is_file():
        parent = read(prior)
        if parent.get("classification") == evidence["classification"]:
            scope = parent.get("budget_scope", parent_run_id)
    evidence["budget_scope"] = scope
    client = None
    try:
        client = settings(root, "paper", discover=False)
        uncertainty = client.ledger.uncertainty()
        evidence |= {
            "model_requested": client.config.model,
            "gateway_id": digest(client.config.endpoint)[:16],
            "pending_billing": uncertainty,
            "pricing_status": "UNVERIFIED" if client.config.pricing is None else "CONFIGURED",
        }
        if uncertainty and client.ledger.blocking_requests(scope):
            raise Blocked(
                "API_RECONCILIATION_REQUIRED",
                "Provider billing for existing requests is unresolved",
            )
        if client.config.pricing is None and not client.ledger.unlimited:
            raise Blocked(
                "BLOCKED_API_PRICING",
                "Verified input, cached and output prices are needed for the live receipt",
            )
        cfg = {
            "validation_budget_scope": scope,
            "initial": 3,
            "initial_agents": 1,
            "parent_pool": 2,
            "pool_size": 2,
            "diversified": False,
            "hierarchy": False,
            "generations": 1,
            "subcycle": 1,
            "leaders": ["creative"],
            "injection_size": 1,
        }
        saved = out / "identity.json"
        reduced = (
            read(saved)["config"].get("single_bar_probe", False)
            if saved.is_file()
            else parent_run_id
            and scope != run_id
            and client.ledger.scope_summary(scope)["transport_attempts"] >= 15
        )
        if reduced:
            cfg.update(single_bar_probe=True, initial=1)
        factors, status = search_paper(
            root,
            profile,
            dataset,
            horizon,
            run_id,
            cfg,
            validation=True,
            parent_run_id=parent_run_id,
        )
        if status != "COMPLETE":
            raise Blocked(status, "The bounded search stopped before a complete validation")
        generations = list((out / "generations").glob("creative-*.json"))
        if not generations or not read(generations[0])["source_parents"]:
            raise Blocked(
                "NO_QUALIFIED_PARENT", "No approved fit parent for a complete live evolution"
            )
        generation = read(generations[0])
        if not generation.get("realized_evolution_children"):
            raise Blocked(
                "NO_QUALIFIED_CHILD",
                "No evolutionary child completed review, execution and fitness",
            )
        feedback = (
            out / "feedback" / f"{digest([['creative', 1, 'generation', 1], 'effective'])}.json"
        )
        if not feedback.is_file() or read(feedback)["status"] != "VERIFIED_MODEL_ANALYSIS":
            raise Blocked(
                "FEEDBACK_NOT_VERIFIED",
                "No model analysis bound to the effective parent sample",
            )
        if not factors:
            raise Blocked(
                "NO_FINAL_ELITE", "Evolution ran, but no reviewed elite survived selection"
            )
        sample = evaluate(root, profile, dataset, horizon, run_id, "Ridge", allow_partial=True)
        if sample["measured"].get("account_status"):
            raise Blocked(
                sample["measured"]["account_status"],
                "Prediction reached the account layer; account blocked",
            )
        evidence.update(
            status="MINIMAL_LIVE_VALIDATION_COMPLETE",
            candidates=len(factors),
            downstream_predictions_sha256=sample["score_sha256"],
        )
    except Blocked as exc:
        evidence.update(status="LIVE_VALIDATION_BLOCKED", blocker=exc.status, reason=exc.reason)
    if client is not None:
        evidence.update(client.ledger.scope_summary(scope))
    checkpoint = out / "status.json"
    if checkpoint.exists() and evidence.get("blocker") != "CHECKPOINT_INTEGRITY":
        evidence["candidates"] = read(checkpoint)["candidates"]
    initial = out / "generations/initial.json"
    if initial.is_file():
        evidence["initial_qualified"] = len(read(initial).get("qualified", []))
        evidence["initial_elites"] = len(read(initial).get("elite", []))
    if (out / "coverage.json").is_file():
        evidence["coverage"] = read(out / "coverage.json")
    trials = [read(file) for file in (out / "trials").glob("*.json")]
    evidence["run_response_count"] = len(list((out / "requests").glob("*.json")))
    evidence["generated_slots"] = sum(
        read(file)["bound_count"] for file in (out / "batches").glob("*.json")
    )
    evidence["reviewed_and_scored"] = sum(row["status"] == "EVALUATED" for row in trials)
    write(out / "live_validation.json", evidence)
    return evidence
