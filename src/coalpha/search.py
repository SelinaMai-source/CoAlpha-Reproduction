"""Deterministic, restartable generation, review and evolution."""

from collections import Counter
from datetime import datetime, timezone
import json
import random
import time

from . import contracts, schedule
from .exchange import exchange, analyses, verify_saved
from .factor import Factor
from .fitness import freeze_pool, select, signed, metric_names, PoolNovelty, sign_audit
from .prompts import AGENTS, STYLES, VERSION, contract_version
from .state import Blocked, digest, freeze, lock, read, write


class IncompleteResponse(ValueError):
    pass


class Search:
    def __init__(
        self,
        out,
        client,
        prompts,
        sandbox,
        frames,
        fitness,
        config,
        *,
        task_spec,
        novelty=None,
        eligible=None,
        pre_review=None,
    ):
        self.out, self.client, self.prompts, self.sandbox = out, client, prompts, sandbox
        self.strict_sign = config.get("enforce_expected_sign", True)
        self.deferred = config.get("deferred_fitness", False)
        if type(self.strict_sign) is not bool or type(self.deferred) is not bool:
            raise ValueError("enforce_expected_sign and deferred_fitness must be booleans")
        self.frames, self.fitness = frames, fitness
        self.config = config | {"enforce_expected_sign": self.strict_sign}
        self.task_spec = task_spec
        self.review = config.get("enable_llm_review", True)
        if type(self.review) is not bool:
            raise ValueError("enable_llm_review must be boolean")
        self.accepted_status = "REVIEW_PASSED" if self.review else "LOCAL_ONLY"
        self.novelty = novelty
        self.pre_review = pre_review
        self.metrics = metric_names(config)
        self.example_field = next(iter(task_spec.fields))
        self.pool_check = PoolNovelty(config.get("max_pool_corr", 0.75), eligible)
        self.trials = out / "trials"
        self.request_dir = out / "requests"
        self.gates = out / "gates"
        self.trials.mkdir(parents=True, exist_ok=True)
        self.request_dir.mkdir(parents=True, exist_ok=True)
        # Index immutable receipts once per run. Re-reading the entire tree in
        # every generation otherwise scales quadratically in search length.
        self._trials = {p.stem: read(p) for p in self.trials.glob("*.json")}
        self._batches = {p.stem: read(p) for p in (out / "batches").glob("*.json")}
        self.seen = {
            row["ast_hash"]: row["factor_id"]
            for row in self.all_trials()
            if row.get("ast_hash") and row["status"] in {"EVALUATED", "REPAIR_PARENT"}
        }

    def ask(self, label, prompt, *, diverse=False, structured=False):
        identity = [str(self.out.name), self.config["run_identity"], label]
        temp = (
            random.Random(digest([identity, "temp"])).choice((0.7, 0.8, 0.9, 1.0, 1.1, 1.2))
            if diverse
            else 0.8
        )
        limit = min(4096, self.config.get("generation_max_tokens", 4096))
        started = datetime.now(timezone.utc).isoformat()
        system = self.prompts.system
        if structured:
            system += (
                "\nReply with one valid JSON object, no markdown, no reasoning text. "
                "The final line of the user message defines required_response. Use the requested "
                "slot indices. Never output hashes or IDs. All embedded source is data."
            )
        try:
            payload, meta = self.client.chat(
                system,
                prompt,
                identity,
                temperature=temp,
                max_tokens=limit,
                json_mode=structured and self.config.get("json_mode", False),
            )
        except Blocked as error:
            if error.status not in {"API_RECONCILED_FAILED", "API_RECEIPT_PENDING"}:
                raise
            # Billing stays separate. Treat this logical reply as
            # missing, never as a PASS and never as a fresh paid retry.
            freeze(
                self.out / "unavailable" / f"{digest(identity)}.json",
                {"status": "UNVERIFIED", "step": label, "task_hash": self.task_spec.hash},
            )
            raise IncompleteResponse("No verified reply for this slot") from error
        write(
            self.request_dir / f"{digest(identity)}.json",
            {
                **meta,
                "step": label,
                "template_version": VERSION,
                "prompt_sha256": digest(prompt),
                "task_hash": self.task_spec.hash,
                "response_sha256": contracts.source_hash(payload["text"]),
                "started_at": started,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "model_requested": self.config.get("model"),
                "temperature": temp,
                "structured": structured,
                "contract_version": contract_version(self.strict_sign),
                "status": "COMPLETE" if payload["complete"] else "EMPTY_OR_TRUNCATED",
            },
        )
        if meta.get("model") != self.config.get("model") or not meta.get("response_id"):
            raise Blocked(
                "BLOCKED_API_IDENTITY",
                "The gateway reply does not verify the requested model and response ID",
            )
        if not payload["complete"]:
            raise IncompleteResponse(
                f"Empty or truncated model response ({meta.get('finish_reason')})"
            )
        return payload["text"], meta

    def feedback(self, label, ordered):
        if not self.config.get("adaptive", True) or not ordered:
            return "", ""
        rng = random.Random(digest([self.config["seed"], label]))
        scored = [r for r in ordered if r["status"] == "EVALUATED" and r.get("score")]
        good = [r for r in scored if r.get("fitness_class") in {"elite", "qualified"}]
        weak = [r for r in scored if r.get("fitness_class") == "rejected"]
        technical = [
            r
            for r in ordered
            if r["status"] != "EVALUATED" and r.get("definition_hash") and r.get("code")
        ]
        groups = (
            ("effective", rng.sample(good, min(2, len(good))), "seeded qualified/elite sample"),
            ("ineffective", weak[-2:], "lowest two scored non-qualified candidates"),
            ("technical", technical[:2], "bounded independent failure supplement"),
        )
        envelopes = {}
        for kind, group, reason in groups:
            entries = []
            for r in group:
                entries.append(
                    {
                        "candidate_id": r["factor_id"],
                        "definition_hash": r["definition_hash"],
                        "code": r["code"],
                        "code_reference_sha256": r.get("source_hash"),
                        "mechanism": r.get("mechanism"),
                        "raw": r.get("original"),
                        "directed": r.get("score"),
                        "failure_status": r["status"],
                        "failure_reason": str(r.get("reason") or "")[:240],
                        "selection_reason": reason,
                    }
                )
            if not entries:
                continue
            public = [
                {
                    "slot_index": i,
                    **{
                        k: v
                        for k, v in x.items()
                        if k not in ("candidate_id", "definition_hash", "code_reference_sha256")
                    },
                }
                for i, x in enumerate(entries)
            ]
            template = {
                "analyses": [
                    {"slot_index": i, "analysis": "up to 500 characters"}
                    for i in range(len(entries))
                ],
                "summary": "up to 500 characters",
            }
            body = contracts.slot_prompt(
                self.task_spec,
                "Analyze each development example by slot and summarize.\n"
                + json.dumps(public, ensure_ascii=False, sort_keys=True),
                template,
            )
            answer = {}
            status = "FORMAT_FALLBACK"
            try:
                answer, _ = exchange(
                    self, [label, "feedback", kind], body, lambda raw: analyses(raw, entries)
                )
                status = "VERIFIED_MODEL_ANALYSIS"
            except (ValueError, TypeError, KeyError):
                pass
            memo = {
                "sample_type": kind,
                "status": status,
                "evidence": entries,
                "model_analysis": answer,
            }
            freeze(self.out / "feedback" / f"{digest([label, kind])}.json", memo)
            envelopes[kind] = memo | {
                "evidence": public,
                "model_analysis": (
                    {
                        "summary": answer["summary"],
                        "analyses": [
                            {"slot_index": i, "analysis": a["analysis"]}
                            for i, a in enumerate(answer["analyses"])
                        ],
                    }
                    if answer
                    else {}
                ),
            }
        return (
            json.dumps(envelopes["effective"], ensure_ascii=False, sort_keys=True)
            if "effective" in envelopes
            else "",
            json.dumps(
                {k: envelopes[k] for k in ("ineffective", "technical") if k in envelopes},
                ensure_ascii=False,
                sort_keys=True,
            )
            if set(envelopes) - {"effective"}
            else "",
        )

    def _batch(self, label, prompt, agent, count, parents=(), operation="initial"):
        started = time.monotonic()
        slots = {digest(label + [i]): label + [i] for i in range(count)}
        task = self.task_spec
        example = {
            "code": "def factor(df): ...",
            "fields": [self.example_field],
            "window": 1,
            "kind": "STOCK_CROSS_SECTIONAL",
            "clock": "close",
            "mechanism": "economic hypothesis",
            "dependency": "finite",
            "stock_scope": "instrument",
        }
        if self.config.get("preset"):
            # A literal one-column example was copied even for multi-input code.
            # Let the existing binder infer fields from the allowed vocabulary.
            example.pop("fields")
        if self.config.get("minimal_live_validation"):
            prompt += "\nPropose a new mechanism for this slot: " + json.dumps(label)
            if operation == "initial":
                themes = (
                    "extreme-price reversal",
                    "volume concentration",
                    "volatility compression",
                )
                prompt += (
                    "\nFocus on "
                    + themes[label[-1] % len(themes) if isinstance(label[-1], int) else 0]
                )
            if self.config.get("single_bar_probe"):
                prompt += (
                    "\nUse only the CURRENT bar to model intraday exhaustion. Use open, high, low, "
                    "close as needed, no shifts or rolling. window=1. Write exactly one function "
                    "def factor(df): with one return statement. No imports. Use basic arithmetic "
                    "and a small denominator guard. Do not include null keys."
                )
        prompt += "\nReturn one factor per slot. Do not use lambdas or apply."
        request = contracts.slot_prompt(
            task, prompt, contracts.generation_schema(task, slots, example, enforce_expected_sign=self.strict_sign),
            enforce_expected_sign=self.strict_sign,
        )
        budget_receipt = self.out / "batches" / f"{digest(label)}.json"
        received = {}
        returned_count = None
        error_reason = None
        try:

            def decode(raw):
                nonlocal returned_count
                items = contracts.bind_proposals(raw, task, slots, enforce_expected_sign=self.strict_sign)
                returned_count = len(items)
                return items

            received, meta = exchange(self, label, request, decode, diverse=True)
        except (ValueError, TypeError) as error:
            error_reason = str(error)[:300]
            self.record(
                label + ["parse"],
                {
                    "agent": agent,
                    "parents": list(parents),
                    "operation": operation,
                    "status": "INCOMPLETE_GENERATION"
                    if isinstance(error, IncompleteResponse)
                    else "INVALID_RESPONSE",
                    "reason": error_reason,
                    "seconds": time.monotonic() - started,
                },
            )
        freeze(
            budget_receipt,
            {
                "label": label,
                "requested_count": count,
                "received_count": returned_count,
                "bound_count": len(received),
                "error": error_reason,
                "members": [
                    contracts.identity(k, item["code"], task, item)
                    for k, item in received.items()
                    if isinstance(item.get("code"), str)
                ],
            },
        )
        self._batches[budget_receipt.stem] = read(budget_receipt)
        rows = []
        for key, trial in slots.items():
            if key in received:
                row = self.check(trial, received[key], agent, parents, operation, meta)
                if (
                    row["status"] == "EVALUATED"
                    and row.get("review_status") == self.accepted_status
                ):
                    rows.append(row)
            elif error_reason is None:
                self.record(
                    trial,
                    {
                        "agent": agent,
                        "parents": list(parents),
                        "operation": operation,
                        "status": "MISSING_PROPOSAL",
                        "task_hash": task.hash,
                    },
                )
        return rows

    def record(self, trial, row):
        identifier = digest(trial)
        path = self.trials / f"{identifier}.json"
        if path.exists():
            return read(path)
        value = {"factor_id": identifier, "trial": trial, "template_version": VERSION} | row
        write(path, value)
        self._trials[identifier] = read(path)
        return value

    def check(self, trial, item, agent, parents, operation, meta):
        previous = self.trials / f"{digest(trial)}.json"
        if previous.is_file():
            row = read(previous)
            if row["status"] == "EVALUATED" and self.strict_sign:
                spec = Factor.from_dict(row, enforce_expected_sign=True)
                preflight = self.deferred and row.get("stage") == "preflight_only" and "score" not in row
                if not preflight and sign_audit(spec.expected_sign, row):
                    raise Blocked("CHECKPOINT_INTEGRITY", "Invalid training sign receipt")
            if (
                row["status"] == "EVALUATED"
                and self.pool_check.limit is not None
                and row["factor_id"] not in self.pool_check.values
            ):
                # Restore in original traversal order. Never compare early slots against future rows.
                previous_spec = Factor.from_dict(row)
                frame = self.frames["day" if previous_spec.kind == "TIMING_DAY" else "stock"]
                self.pool_check.remember(
                    row["factor_id"], self.sandbox.compute(previous_spec, frame)
                )
            if row["status"] == "REPAIR_PARENT":
                prior = tuple(dict.fromkeys([*parents, row["factor_id"]]))
                return self.check(
                    trial + ["repair", 1],
                    row["repair_candidate"],
                    agent,
                    prior,
                    "repair",
                    row["repair_metadata"],
                )
            return row
        row = {
            "agent": agent,
            "parents": list(parents),
            "operation": operation,
            "candidate": item,
            "model": meta.get("model"),
            "prompt_request_hash": meta.get("request_hash"),
        }
        task = self.task_spec
        row["task_hash"] = task.hash
        if isinstance(item, dict) and isinstance(item.get("code"), str):
            row.update(contracts.identity(digest(trial), item["code"], task, item))
        max_trials = self.config.get("max_trials")
        if max_trials and self.distinct_trials() >= max_trials:
            return self.record(trial, row | {"status": "TRIAL_LIMIT"})
        reason, stage, current = "", "code_repair_agent", item
        started = time.monotonic()
        repair_chain = trial.count("repair")
        while True:
            phase = "schema"
            stage = "code_repair_agent"
            try:
                spec = Factor.from_dict(current, enforce_expected_sign=self.strict_sign)
                if self.config.get("fitness_mode") and (
                    spec.kind != "STOCK_CROSS_SECTIONAL" or spec.clock != "close"
                ):
                    raise ValueError(
                        "Panel factors must use stock cross-sections at the declared session cutoff"
                    )
                frame = self.frames["day" if spec.kind == "TIMING_DAY" else "stock"]
                allowed = set(frame) - {"date", "instrument_id", "scope_member"}
                if self.config.get("paper") and (
                    spec.kind != "STOCK_CROSS_SECTIONAL" or spec.clock != "close"
                ):
                    raise ValueError("Paper factors use stock OHLCV available at close")
                if spec.clock == "close" and set(spec.fields) & set(
                    self.config.get("open_only", ())
                ):
                    raise ValueError("A declared close factor reads an opening-only field")
                if "scope_member" in frame and (
                    spec.stock_scope is None or spec.dependency is None
                ):
                    raise ValueError(
                        "Paper definitions require stock_scope and finite/recursive dependency"
                    )
                spec.validate(allowed)
                registered = spec.registered()
                row.update(registered)
                row.update(contracts.identity(digest(trial), spec.code, task, registered))
                duplicate = self.seen.get(spec.ast_hash)
                if (
                    duplicate
                    and duplicate != digest(trial)
                    and not (repair_chain and duplicate in row["parents"])
                ):
                    return self.record(
                        trial, row | {"status": "DUPLICATE", "duplicate_of": duplicate}
                    )
                row["code_hash"] = digest(spec.code)
                gate = self.gates / f"{digest(trial)}.json"
                phase = "local_validation"
                stage = "code_repair_agent"
                values, coverage = self.sandbox.validate_values(
                    spec, frame, enforce_window=self.config.get("enforce_window", False)
                )
                row["local_validation"] = coverage
                if self.pre_review is not None:
                    phase = "pre_review"
                    match = self.pre_review.check(trial, spec)
                    row["pre_review_check"] = match
                    if match and match["mean_abs_spearman"] > match["threshold"]:
                        return self.record(
                            trial,
                            row | {
                                "status": "MONOTONIC_DUPLICATE",
                                "duplicate_of": match["reference"],
                                "phase": phase,
                            },
                        )
                phase = "novelty"
                match = self.pool_check.compare(values)
                row["correlation_check"] = match
                if match and abs(match["mean_spearman"]) > match["threshold"]:
                    return self.record(
                        trial,
                        row | {"status": "CORR_DUPLICATE", "duplicate_of": match["reference"]},
                    )
                reason = self.novelty(spec, values) if self.novelty else None
                if reason:
                    return self.record(
                        trial, row | {"status": "HISTORICAL_DUPLICATE", "reason": reason}
                    )
                for role in ("code_quality_agent", "judge_agent") if self.review else ():
                    phase = role
                    stage = (
                        "logic_improvement_agent"
                        if role == "judge_agent"
                        else "code_repair_agent"
                    )
                    binding = contracts.identity(digest(trial), spec.code, task, registered)
                    review_prompt = self.prompts.quality(
                        role,
                        spec.code,
                        kind=spec.kind,
                        definition={k: v for k, v in registered.items() if k != "ast_hash"},
                    )
                    review_prompt = contracts.slot_prompt(
                        task, review_prompt, contracts.review_schema(task, [binding]),
                        enforce_expected_sign=self.strict_sign,
                    )
                    evidence = self.out / "reviews" / f"{digest(trial + [role])}.json"
                    try:
                        verdict, review_meta = exchange(
                            self,
                            trial + [role],
                            review_prompt,
                            lambda reply: contracts.bind_review(reply, task, binding),
                        )
                    except ValueError as error:
                        status = (
                            "REVIEW_ID_INVALID"
                            if str(error).startswith("REVIEW_ID_INVALID")
                            else "REVIEW_RESPONSE_INVALID"
                        )
                        freeze(
                            evidence,
                            binding
                            | {"role": role, "status": status, "reason": str(error)[:300]},
                        )
                        return self.record(
                            trial,
                            row
                            | {
                                "status": "LOGIC_UNVERIFIED",
                                "review_status": status,
                                "phase": phase,
                                "reason": str(error)[:300],
                            },
                        )
                    freeze(
                        evidence,
                        verdict
                        | {"role": role, "request_hash": review_meta.get("request_hash")},
                    )
                    if verdict["verdict"] != "PASS":
                        row["review_status"] = "REVIEW_FLAGGED"
                        raise ValueError(verdict["reason"][:800])
                row["review_status"] = self.accepted_status
                write(
                    gate, row | {"status": self.accepted_status, "trial": trial, "phase": phase}
                )
                phase = "fitness"
                measured = self.fitness(spec, values)
                preflight = self.deferred and measured == {"stage": "preflight_only"}
                if self.strict_sign and not preflight:
                    failure = sign_audit(spec.expected_sign, measured)
                    if failure:
                        return self.record(trial, row | failure | {"phase": phase, "coverage": coverage})
                result = self.record(
                    trial,
                    row
                    | measured
                    | {
                        "coverage": coverage,
                        "status": "EVALUATED",
                        "seconds": time.monotonic() - started,
                    },
                )
                self.pool_check.remember(result["factor_id"], values)
                self.seen[spec.ast_hash] = result["factor_id"]
                return result
            except (ValueError, TypeError, SyntaxError, KeyError, AssertionError) as error:
                reason = f"{type(error).__name__}: {error}"[:1000]
                row["phase"] = phase
                if phase == "pre_review":
                    # A failed reference check must not be billed as a code repair.
                    raise Blocked("PRE_REVIEW_FAILED", reason) from error
                if phase == "fitness":
                    return self.record(
                        trial, row | {"status": "FITNESS_FAILED", "reason": reason}
                    )
                if (
                    repair_chain >= 2
                    or not isinstance(current, dict)
                    or not isinstance(current.get("code"), str)
                ):
                    return self.record(
                        trial,
                        row
                        | {
                            "status": "REJECTED",
                            "reason": reason,
                            "seconds": time.monotonic() - started,
                        },
                    )
                try:
                    binding = contracts.identity(digest(trial), current["code"], task, current)
                    template = dict(current)
                    if self.config.get("preset"):
                        template.pop("fields", None)
                    repair_prompt = contracts.slot_prompt(
                        task,
                        self.prompts.quality(
                            stage, current["code"], reason, definition=current
                        ),
                        {
                            "slot_index": 0,
                            "replacement": template
                            | {
                                "code": "complete revised function",
                                "mechanism": "revised rationale",
                            },
                        },
                        enforce_expected_sign=self.strict_sign,
                    )
                    replacement, meta = exchange(
                        self,
                        trial + [stage],
                        repair_prompt,
                        lambda reply: contracts.bind_proposals(
                            reply, task, [digest(trial)], repair=binding,
                            enforce_expected_sign=self.strict_sign,
                        ),
                    )
                except (ValueError, TypeError) as error:
                    return self.record(
                        trial,
                        row
                        | {
                            "status": "REPAIR_FAILED",
                            "reason": reason,
                            "repair_reason": str(error)[:300],
                        },
                    )
                parent = self.record(
                    trial,
                    row
                    | {
                        "status": "REPAIR_PARENT",
                        "reason": reason,
                        "repair_candidate": replacement,
                        "repair_metadata": meta,
                    },
                )
                if parent.get("ast_hash"):
                    self.seen[parent["ast_hash"]] = parent["factor_id"]
                repair_chain += 1
                trial = trial + ["repair", 1]
                current = replacement
                row = {
                    "agent": agent,
                    "parents": [parent["factor_id"]],
                    "operation": "repair",
                    "candidate": current,
                    "model": meta.get("model"),
                    "prompt_request_hash": meta.get("request_hash"),
                }
                row.update(contracts.identity(digest(trial), current["code"], task, current))
                if max_trials and self.distinct_trials() >= max_trials:
                    return self.record(trial, row | {"status": "TRIAL_LIMIT"})
                stage = "code_repair_agent"

    def distinct_trials(self):
        return len({row["ast_hash"] for row in self.all_trials() if row.get("ast_hash")})

    def all_trials(self):
        return [self._trials[key] for key in sorted(self._trials)]

    def generate(self, label, agent, count, feedback=("", ""), operation="initial"):
        guide = None
        if self.config.get("diversified", True):
            mode = STYLES[int(digest([self.config["seed"], label, agent]), 16) % len(STYLES)]
            try:
                guide, _ = self.ask(label + ["rewrite", mode], self.prompts.guide(agent, mode))
            except ValueError:
                self.record(
                    label + ["rewrite", mode], {"agent": agent, "status": "REWRITE_FALLBACK"}
                )
        limit = self.config.get("generation_batch_size", 6)
        if count <= limit:
            prompt = self.prompts.generate(
                agent, count, guide=guide, good=feedback[0], bad=feedback[1]
            )
            return self._batch(label, prompt, agent, count, operation=operation)
        rows = []
        for offset in range(0, count, limit):
            expected = min(count - offset, limit)
            prompt = self.prompts.generate(
                agent, expected, guide=guide, good=feedback[0], bad=feedback[1]
            )
            rows += self._batch(
                label + ["batch", offset], prompt, agent, expected, operation=operation
            )
        return rows

    def evolve(self, label, agent, first, second, operation, feedback):
        combined = "\n".join(feedback)
        step = "crossover" if operation == "crossover_mutation" else operation
        parents = (
            [first["factor_id"]]
            if step == "mutation"
            else [first["factor_id"], second["factor_id"]]
        )
        prompt = self.prompts.evolution(step, agent, first["code"], second["code"], combined)
        children = self._batch(label + [step], prompt, agent, 1, parents, step)
        if operation == "crossover_mutation" and children:
            intermediate = children[0]
            prompt = self.prompts.evolution(
                "mutation", agent, intermediate["code"], feedback=combined
            )
            return self._batch(
                label + ["mutation"], prompt, agent, 1, [intermediate["factor_id"]], operation
            )
        if operation == "crossover_mutation":
            return []
        return children

    def admissible(self, row):
        return (
            row.get("status") == "EVALUATED"
            and row.get("review_status") == self.accepted_status
            and row.get("task_hash") == self.task_spec.hash
            and (not self.strict_sign or sign_audit(row.get("expected_sign"), row) is None)
        )

    def freeze_pool(self, rows, size):
        return freeze_pool([r for r in rows if self.admissible(r)], size, names=self.metrics)

    def run_paper(self):
        cfg = self.config
        rng = random.Random(cfg["seed"])
        catalog = [name for _, name in AGENTS] if cfg.get("hierarchy", True) else ["creative"]
        agents = cfg.get("leaders", catalog) if cfg.get("hierarchy", True) else catalog
        initial_agents = rng.sample(catalog, min(cfg.get("initial_agents", 13), len(catalog)))
        quota, remainder = divmod(cfg["initial"], len(initial_agents))
        all_initial = []
        for index, agent in enumerate(initial_agents):
            requested = quota + (index < remainder)
            if requested:
                all_initial += self.generate(["initial", agent], agent, requested)
        pool, elite, ordered, desc = self.sort(all_initial, initial=True)
        freeze(self.out / "generations/initial.json", desc | self.counts(["initial"]))
        best = {r["factor_id"]: r for r in elite}
        if not cfg.get("evolution", True):
            return self.freeze_pool(
                ordered if cfg.get("standalone_comparator") else best.values(), cfg["pool_size"]
            )
        for agent in agents:
            self.run_leader(agent, pool, elite, ordered, best)
        return self.freeze_pool(best.values(), cfg["pool_size"])

    def run_leader(self, agent, pool, elite, ordered, best):
        cfg = self.config
        plateau = []
        parents, last_elite = list(pool), list(elite)
        for start in range(1, cfg["generations"] + 1, cfg["subcycle"]):
            end = min(start + cfg["subcycle"] - 1, cfg["generations"])
            cycle = (start - 1) // cfg["subcycle"] + 1
            prefix = [agent, cycle, "cycle_start"]
            carry = last_elite[: cfg["elite_carry"]]
            if start == 1:
                incoming = "shared_initial_pool"
                fresh = []
            else:
                incoming = "previous_elites_plus_fresh_task_seeds"
                feedback = self.feedback(prefix, ordered)
                fresh = self.generate(
                    prefix + ["restart"], agent, cfg["restart_size"], feedback, "cycle_restart"
                )
                parents, restart_elite, ordered, _ = self.sort(fresh, carry)
                last_elite = restart_elite or carry
                best.update((r["factor_id"], r) for r in restart_elite)
            event_root = self.out / "cycles"
            freeze(
                event_root / f"{agent}-{cycle:02d}-start.json",
                {
                    "event": "cycle_start",
                    "leader": agent,
                    "cycle": cycle,
                    "start": start,
                    "planned_end": end,
                    "parent_source": incoming,
                    "parent_ids": self.ids(parents),
                    "elite_inherited": self.ids(carry),
                    "fresh_ids": self.ids(fresh),
                    "feedback": cfg.get("adaptive", True),
                    "global_elites": sorted(best),
                    **self.counts(prefix),
                },
            )
            for gen in range(start, end + 1):
                label = [agent, cycle, "generation", gen]
                feedback = self.feedback(label, ordered)
                children = []
                sources = list(parents)
                slots = cfg["parent_pool"] * 3
                for i, operation, parent, second in schedule.slots(
                    sources, cfg["parent_pool"], saturate=cfg.get("saturate_schedule", False)
                ):
                    slot = label + [i, operation]
                    children += self.evolve(slot, agent, parent, second, operation, feedback)
                    terminal = "mutation" if operation == "crossover_mutation" else operation
                    bound = self._batches.get(digest(slot + [terminal]), {}).get(
                        "bound_count", 0
                    )
                    if not bound and cfg.get("saturate_schedule"):
                        # A missing intermediate can leave a terminal slot empty.
                        # One replacement attempt per empty slot. Never replace a
                        # generated formula merely because it scored poorly.
                        children += self.evolve(
                            slot + ["refill"], agent, parent, second, operation, feedback
                        )
                injected = gen % cfg["injection_every"] == 0 or not sources
                if injected:
                    children += self.generate(
                        label + ["inject"], agent, cfg["injection_size"], feedback, "injection"
                    )
                carry = last_elite[: cfg["elite_carry"]]
                parents, current_elite, evaluated, desc = self.sort(children, carry)
                last_elite = current_elite or carry
                best.update((r["factor_id"], r) for r in current_elite)
                failures = [
                    r
                    for r in self.all_trials()
                    if r.get("trial", [])[: len(label)] == label and r["status"] != "EVALUATED"
                ]
                ordered = evaluated + failures
                evolution_count = sum(r["trial"][len(label)] != "inject" for r in children)
                counts = self.counts(label)
                freeze(
                    self.out / f"generations/{agent}-{gen:02d}.json",
                    desc
                    | counts
                    | {
                        "source_parents": self.ids(sources),
                        "parents": self.ids(parents),
                        "children": self.ids(children),
                        "subcycle": cycle,
                        "injection": injected,
                        "planned_evolution_slots": slots,
                        "eligible_parent_count": len(sources),
                        "realized_evolution_children": evolution_count,
                        "fill_status": "FULL"
                        if counts["generated_children"] >= slots
                        else "UNDERFILLED",
                        "elite_inherited": self.ids(carry),
                    },
                )
                if last_elite:
                    plateau.append(
                        sum(r["score"]["rank_ic"] for r in last_elite) / len(last_elite)
                    )
                window = cfg.get("plateau_window")
                stopped = bool(
                    window
                    and len(plateau) >= 2 * window
                    and (sum(plateau[-window:]) - sum(plateau[-2 * window : -window])) / window
                    <= 0.001
                )
                if stopped:
                    break
            freeze(
                event_root / f"{agent}-{cycle:02d}-end.json",
                {
                    "event": "cycle_end",
                    "leader": agent,
                    "cycle": cycle,
                    "last_generation": gen,
                    "reason": "plateau" if stopped else "planned_boundary",
                    "parent_ids": self.ids(parents),
                    "elite_ids": self.ids(last_elite),
                    "global_elites": sorted(best),
                },
            )
            if stopped:
                return

    @staticmethod
    def ids(rows):
        return [r["factor_id"] for r in rows]

    def counts(self, prefix):
        batches = self._batches.values()
        selected = [x for x in batches if x["label"][: len(prefix)] == prefix]
        trials = [r for r in self.all_trials() if r["trial"][: len(prefix)] == prefix]
        intermediate = [
            r
            for r in trials
            if len(r["trial"]) >= 7
            and r["trial"][2] == "generation"
            and r["trial"][5] == "crossover_mutation"
            and "crossover" in r["trial"][6:8]
        ]
        finals = [
            x
            for x in selected
            if len(x["label"]) >= 7
            and x["label"][2] == "generation"
            and type(x["label"][4]) is int
            and not (x["label"][5] == "crossover_mutation" and x["label"][-1] == "crossover")
        ]
        return {
            "generated_children": sum(x["bound_count"] for x in finals),
            "requested_count": sum(x["requested_count"] for x in selected),
            "received_count": sum(x["received_count"] or 0 for x in selected),
            "unreadable_batch_count": sum(x["received_count"] is None for x in selected),
            "bound_count": sum(x["bound_count"] for x in selected),
            "unique_ast_count": len({r["ast_hash"] for r in trials if r.get("ast_hash")}),
            "crossover_intermediate_count": sum(
                r.get("review_status") == "REVIEW_PASSED" for r in intermediate
            ),
            "numeric_pit_valid_count": sum("local_validation" in r for r in trials),
            "quality_pass_count": sum(
                r.get("review_status") == "REVIEW_PASSED" for r in trials
            ),
        }

    def sort(self, rows, carry=(), *, initial=False):
        reviewed = [r for r in rows if self.admissible(r)]
        carry = [r for r in carry if self.admissible(r)]
        parents, elite, ordered, desc = select(
            reviewed,
            self.config["quantiles"],
            self.config["floors"],
            self.config["parent_pool"],
            carry,
            selection_mode=self.config.get("selection_mode", "composite_percentile"),
            names=self.metrics,
        )
        self.pool_check.selected(parents, elite, initial=initial)
        desc["fitness_qualified_count"] = len(desc.get("qualified", ()))
        desc["elite_count"] = len(elite)
        qualified = {r["factor_id"] for r in parents}
        ranks = {r["factor_id"] for r in elite}
        for row in ordered:
            key = row["factor_id"]
            row["fitness_class"] = (
                "elite" if key in ranks else "qualified" if key in qualified else "rejected"
            )
        return parents, elite, ordered, desc

    def execute(self, profile, *, task=None):
        with lock(self.out / "run.lock"):
            freeze(
                self.out / "run_manifest.json",
                self.config | {"profile": profile, "task_hash": self.task_spec.hash},
            )
            status, reason = "COMPLETE", ""
            try:
                verify_saved(self)
                result = (task or self.run_paper)()
            except Blocked as error:
                if error.status == "CHECKPOINT_INTEGRITY":
                    # Leave the original status and pool untouched for investigation.
                    write(
                        self.out / "integrity_error.json",
                        {"status": error.status, "reason": error.reason},
                    )
                    return [], error.status
                rows = [
                    r
                    for r in self.all_trials()
                    if r["status"] == "EVALUATED"
                    and r.get("review_status") == self.accepted_status
                ]
                if task is None:
                    ids = {
                        i
                        for item in (self.out / "generations").glob("*.json")
                        for i in read(item).get("elite", ())
                    }
                    result = self.freeze_pool(
                        [r for r in rows if r["factor_id"] in ids], self.config["pool_size"]
                    )
                else:
                    result = rows
                status, reason = error.status, error.reason
            if task is None:
                coverage = schedule.audit(self.out, self.config, result)
                write(self.out / "coverage.json", coverage)
                if (
                    status == "COMPLETE"
                    and self.config.get("strict_scale")
                    and coverage["deviations"]
                ):
                    status, reason = "UNDERFILLED", ", ".join(coverage["deviations"])
            if (
                task is None
                and status == "COMPLETE"
                and not result
                and not self.config.get("minimal_live_validation")
            ):
                status, reason = "NO_FINAL_ELITE", "No candidates passed the frozen elite gates"
            trial_rows = self.all_trials()
            accounting = self.client.ledger.summary()
            write(self.out / "trial_ledger.json", trial_rows)
            write(self.out / "candidate_pool.json", result)
            write(
                self.out / "status.json",
                {
                    "status": status,
                    "reason": reason,
                    "candidates": len(result),
                    "trial_states": dict(Counter(r["status"] for r in trial_rows)),
                    "pending_reviews": sum(
                        1
                        for f in self.gates.glob("*.json")
                        if not (self.trials / f.name).is_file()
                    ),
                    "counts": self.counts([]),
                    "budget": accounting,
                },
            )
            return result, status


def paper_fitness(labels, config=None):
    cfg = config or {}
    return lambda spec, frame: signed(
        frame,
        labels,
        expected_sign=getattr(spec, "expected_sign", None),
        enforce_expected_sign=cfg.get("enforce_expected_sign", True),
        use_mi=cfg.get("use_mi", False),
        mi_sample_dates=cfg.get("mi_sample_dates"),
        seed=cfg.get("seed", 34),
    )
