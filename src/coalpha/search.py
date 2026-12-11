"""Deterministic, restartable generation, review and evolution."""
from collections import Counter
import random
import time

from .factor import Factor
from .fitness import freeze_pool, select, signed
from .prompts import AGENTS, CONTRACT_VERSION, STYLES, VERSION, candidates, parse_json
from .state import Blocked, digest, freeze, lock, read, write


class IncompleteResponse(ValueError):
    pass


class Search:
    def __init__(self, out, client, prompts, sandbox, frames, fitness, config, *, novelty=None):
        self.out, self.client, self.prompts, self.sandbox = out, client, prompts, sandbox
        self.frames, self.fitness, self.config = frames, fitness, config
        self.novelty = novelty or (lambda *_: None)
        self.trials = out / "trials"
        self.request_dir = out / "requests"
        self.gates = out / "gates"
        self.trials.mkdir(parents=True, exist_ok=True)
        self.request_dir.mkdir(parents=True, exist_ok=True)
        self.seen = {row["ast_hash"]: row["factor_id"] for row in self.all_trials()
                     if row.get("ast_hash") and row["status"] != "DUPLICATE"}

    def ask(self, label, prompt, *, diverse=False, structured=False):
        identity = [str(self.out.name), self.config["run_identity"], label]
        temp = random.Random(digest([identity, "temp"])).choice((.7, .8, .9, 1., 1.1, 1.2)) if diverse else .8
        limit = (4096 if "rewrite" in label or "feedback" in label
                 else self.config.get("generation_max_tokens", 4096))
        payload, meta = self.client.chat(self.prompts.system, prompt, identity, temperature=temp, max_tokens=limit,
                                         json_mode=structured and self.config.get("json_mode", False))
        write(self.request_dir / f"{digest(identity)}.json", {
            **meta, "step": label, "template_version": VERSION, "prompt_sha256": digest(prompt),
            "temperature": temp, "structured": structured,
            "contract_version": CONTRACT_VERSION, "status": "COMPLETE" if payload["complete"] else "EMPTY_OR_TRUNCATED",
        })
        if not payload["complete"]:
            raise IncompleteResponse(f"Empty or truncated model response ({meta.get('finish_reason')})")
        return payload["text"], meta

    def feedback(self, label, ordered):
        if not self.config.get("adaptive", True) or not ordered:
            return "", ""
        rng = random.Random(digest(label))
        good = [r for r in ordered if r.get("fitness_class") in {"elite", "qualified"}]
        bad = [r for r in ordered if r.get("fitness_class") not in {"elite", "qualified"}]
        summaries = []
        for kind, group in (("effective", rng.sample(good, min(2, len(good)))),
                            ("ineffective", bad[-2:])):
            if not group:
                summaries.append("")
                continue
            entries = [{"mechanism": r["mechanism"], "metrics": r.get("score"), "status": r["status"]} for r in group]
            prompt = ("Summarize the mechanisms and numerical lessons from the following development-only "
                      f"{kind} factors in up to three sentences. Give concise conclusions.\n{entries}")
            try:
                summary, _ = self.ask([label, "feedback", kind], prompt)
            except ValueError:
                summary = str(entries)
            summaries.append(summary)
        return tuple(summaries)

    def _batch(self, label, prompt, agent, count, parents=(), operation="initial"):
        started = time.monotonic()
        try:
            raw, meta = self.ask(label, prompt, diverse=True, structured=True)
            received = candidates(raw)
        except (ValueError, TypeError) as error:
            self.record(label + ["parse"], {"agent": agent, "parents": list(parents), "operation": operation,
                        "status": "INCOMPLETE_GENERATION" if isinstance(error, IncompleteResponse) else "INVALID_RESPONSE",
                        "reason": str(error)[:300], "seconds": time.monotonic() - started})
            return []
        rows = []
        if len(received) != count:
            self.record(label + ["count"], {"agent": agent, "parents": list(parents), "operation": operation,
                        "status": "RESPONSE_COUNT_MISMATCH", "requested": count, "received": len(received)})
        for index, item in enumerate(received):
            trial = label + [index]
            if index >= count:
                self.record(trial, {"agent": agent, "parents": list(parents), "operation": operation,
                            "status": "EXCESS_RESPONSE", "candidate": item})
                continue
            row = self.check(trial, item, agent, parents, operation, meta)
            if row and row["status"] == "EVALUATED":
                rows.append(row)
        return rows

    def record(self, trial, row):
        identifier = digest(trial)
        path = self.trials / f"{identifier}.json"
        if path.exists():
            return read(path)
        value = {"factor_id": identifier, "trial": trial, "template_version": VERSION} | row
        write(path, value)
        return value

    def check(self, trial, item, agent, parents, operation, meta):
        previous = self.trials / f"{digest(trial)}.json"
        if previous.is_file():
            row = read(previous)
            if row["status"] == "REPAIR_PARENT":
                prior = tuple(dict.fromkeys([*parents, row["factor_id"]]))
                return self.check(trial + ["repair", 1], row["repair_candidate"], agent, prior, "repair",
                                  row["repair_metadata"])
            return row
        row = {"agent": agent, "parents": list(parents), "operation": operation, "candidate": item,
               "model": meta.get("model"), "prompt_request_hash": meta.get("request_hash")}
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
                spec = Factor.from_dict(current)
                frame = self.frames["day" if spec.kind == "TIMING_DAY" else "stock"]
                allowed = set(frame) - {"date", "instrument_id"}
                if self.config.get("paper") and (spec.kind != "STOCK_CROSS_SECTIONAL" or spec.clock != "close"):
                    raise ValueError("Paper factors use stock OHLCV available at close")
                if spec.clock == "close" and set(spec.fields) & set(self.config.get("open_only", ())):
                    raise ValueError("A declared close factor reads an opening-only field")
                spec.validate(allowed)
                row.update(spec.registered())
                duplicate = self.seen.get(spec.ast_hash)
                if duplicate and duplicate != digest(trial):
                    return self.record(trial, row | {"status": "DUPLICATE", "duplicate_of": duplicate})
                row["code_hash"] = digest(spec.code)
                phase = "local_validation"
                values, coverage = self.sandbox.validate_values(spec, frame)
                row["local_validation"] = coverage
                reason = self.novelty(spec, values)
                gate = self.gates / f"{digest(trial)}.json"
                write(gate, row | {"status": "LOCAL_VALIDATED", "trial": trial})
                if reason:
                    return self.record(trial, row | {"status": "HISTORICAL_DUPLICATE", "reason": reason})
                for role in ("code_quality_agent", "judge_agent"):
                    phase = role
                    stage = "logic_improvement_agent" if role == "judge_agent" else "code_repair_agent"
                    try:
                        review, _ = self.ask(trial + [role], self.prompts.quality(role, spec.code, kind=spec.kind),
                                             structured=True)
                        reply = parse_json(review)
                        if not isinstance(reply, dict) or type(reply.get("pass")) is not bool:
                            raise ValueError("Malformed review")
                    except ValueError as error:
                        return self.record(trial, row | {"status": "REVIEW_RESPONSE_INVALID", "phase": phase,
                                                         "reason": str(error)[:300]})
                    if not reply["pass"]:
                        raise ValueError(str(reply.get("reason", "Review did not pass"))[:800])
                    write(gate, row | {"status": "REVIEW_PASSED", "trial": trial, "phase": phase})
                phase = "fitness"
                measured = self.fitness(spec, values)
                result = self.record(trial, row | measured | {"coverage": coverage, "status": "EVALUATED",
                                                               "seconds": time.monotonic() - started})
                self.seen[spec.ast_hash] = result["factor_id"]
                return result
            except (ValueError, TypeError, SyntaxError, KeyError, AssertionError) as error:
                reason = str(error)[:1000]
                row["phase"] = phase
                if phase == "fitness":
                    return self.record(trial, row | {"status": "FITNESS_FAILED", "reason": reason})
                if repair_chain >= 2 or not isinstance(current, dict) or not isinstance(current.get("code"), str):
                    return self.record(trial, row | {"status": "REJECTED", "reason": reason,
                                                     "seconds": time.monotonic() - started})
                try:
                    fixed, meta = self.ask(trial + [stage], self.prompts.quality(stage, current["code"], reason),
                                           structured=True)
                    replacement = candidates(fixed)[0]
                except (ValueError, TypeError) as error:
                    return self.record(trial, row | {"status": "REPAIR_FAILED", "reason": reason,
                                                     "repair_reason": str(error)[:300]})
                parent = self.record(trial, row | {"status": "REPAIR_PARENT", "reason": reason,
                                                          "repair_candidate": replacement, "repair_metadata": meta})
                if parent.get("ast_hash"):
                    self.seen[parent["ast_hash"]] = parent["factor_id"]
                repair_chain += 1
                trial = trial + ["repair", 1]
                current = replacement
                row = {"agent": agent, "parents": [parent["factor_id"]], "operation": "repair",
                       "candidate": current, "model": meta.get("model"), "prompt_request_hash": meta.get("request_hash")}
                if max_trials and self.distinct_trials() >= max_trials:
                    return self.record(trial, row | {"status": "TRIAL_LIMIT"})
                stage = "code_repair_agent"

    def distinct_trials(self):
        return len({row["ast_hash"] for row in self.all_trials() if row.get("ast_hash")})

    def all_trials(self):
        return [read(path) for path in sorted(self.trials.glob("*.json"))]

    def generate(self, label, agent, count, feedback=("", ""), operation="initial"):
        guide = None
        if self.config.get("diversified", True):
            mode = random.Random(digest([label, "style"])).choice(STYLES)
            try:
                guide, _ = self.ask(label + ["rewrite", mode], self.prompts.guide(agent, mode))
            except ValueError:
                self.record(label + ["rewrite", mode], {"agent": agent, "status": "REWRITE_FALLBACK"})
        limit = self.config.get("generation_batch_size", 6)
        if count <= limit:
            prompt = self.prompts.generate(agent, count, guide=guide, good=feedback[0], bad=feedback[1])
            return self._batch(label, prompt, agent, count, operation=operation)
        rows = []
        for offset in range(0, count, limit):
            expected = min(count - offset, limit)
            prompt = self.prompts.generate(agent, expected, guide=guide, good=feedback[0], bad=feedback[1])
            rows += self._batch(label + ["batch", offset], prompt, agent, expected, operation=operation)
        return rows

    def evolve(self, label, agent, first, second, operation, feedback):
        combined = "\n".join(feedback)
        step = "crossover" if operation == "crossover_mutation" else operation
        parents = [first["factor_id"]] if step == "mutation" else [first["factor_id"], second["factor_id"]]
        prompt = self.prompts.evolution(step, agent, first["code"], second["code"], combined)
        children = self._batch(label + [step], prompt, agent, 1, parents, step)
        if operation == "crossover_mutation" and children:
            intermediate = children[0]
            prompt = self.prompts.evolution("mutation", agent, intermediate["code"], feedback=combined)
            return self._batch(label + ["mutation"], prompt, agent, 1, [intermediate["factor_id"]], operation)
        return children

    def run_paper(self):
        cfg = self.config
        rng = random.Random(cfg["seed"])
        catalog = [name for _, name in AGENTS] if cfg.get("hierarchy", True) else ["creative"]
        agents = cfg.get("leaders", catalog)
        initial_agents = rng.sample(catalog, min(13, len(catalog)))
        initial, remainder = divmod(cfg["initial"], len(initial_agents))
        all_initial = []
        for index, agent in enumerate(initial_agents):
            requested = initial + (index < remainder)
            for offset in range(0, requested, 6):
                all_initial += self.generate(["initial", agent, offset], agent, min(6, requested-offset))
        pool, elite, ordered, desc = self.sort(all_initial)
        write(self.out / "generations/initial.json", desc)
        if not cfg.get("evolution", True):
            return freeze_pool(ordered, cfg["pool_size"])
        best = list(elite)
        for agent in agents:
            parents, last_elite = list(pool), list(elite)
            ordered = list(ordered if agent == agents[0] else pool)
            plateau = []
            for gen in range(1, cfg["generations"] + 1):
                label = [agent, gen]
                feedback = self.feedback(label, ordered)
                children = []
                sources = parents or pool
                for i, parent in enumerate(sources):
                    second = sources[(i + 1) % len(sources)]
                    for operation in ("mutation", "crossover", "crossover_mutation"):
                        if operation != "mutation" and second["factor_id"] == parent["factor_id"]:
                            continue
                        children += self.evolve(label + [i, operation], agent, parent, second, operation, feedback)
                if gen % 2 == 0 or not sources:
                    children += self.generate(label + ["inject"], agent, 6, feedback, "injection")
                carry = last_elite[:2]
                parents, last_elite, ordered, desc = self.sort([*parents, *children], carry)
                best += last_elite
                desc.update({"parents": [r["factor_id"] for r in parents],
                             "children": [r["factor_id"] for r in children],
                             "subcycle": (gen - 1) // cfg["subcycle"] + 1})
                write(self.out / f"generations/{agent}-{gen:02d}.json", desc)
                if last_elite:
                    plateau.append(sum(r["score"]["rank_ic"] for r in last_elite) / len(last_elite))
                win = cfg.get("plateau_window")
                if win and len(plateau) >= 2 * win:
                    delta = (sum(plateau[-win:]) - sum(plateau[-2*win:-win])) / win
                    if delta <= .001:
                        break
        return freeze_pool(best, cfg["pool_size"])

    def sort(self, rows, carry=()):
        parents, elite, ordered, desc = select(rows, self.config["quantiles"], self.config["floors"],
                                              self.config["parent_pool"], carry)
        qualified = {r["factor_id"] for r in parents}
        ranks = {r["factor_id"] for r in elite}
        for row in ordered:
            key = row["factor_id"]
            row["fitness_class"] = "elite" if key in ranks else "qualified" if key in qualified else "rejected"
        return parents, elite, ordered, desc

    def execute(self, profile, *, task=None):
        with lock(self.out / "run.lock"):
            freeze(self.out / "run_manifest.json", self.config | {"profile": profile})
            status, reason = "COMPLETE", ""
            try:
                result = (task or self.run_paper)()
            except Blocked as error:
                rows = [r for r in self.all_trials() if r["status"] == "EVALUATED"]
                if task is None:
                    ids = {i for item in (self.out / "generations").glob("*.json") for i in read(item).get("elite", ())}
                    result = freeze_pool([r for r in rows if r["factor_id"] in ids], self.config["pool_size"])
                else:
                    result = rows
                status, reason = error.status, error.reason
            trial_rows = self.all_trials()
            accounting = self.client.ledger.summary()
            write(self.out / "trial_ledger.json", trial_rows)
            write(self.out / "candidate_pool.json", result)
            write(self.out / "status.json", {"status": status, "reason": reason, "candidates": len(result),
                                             "trial_states": dict(Counter(r["status"] for r in trial_rows)),
                                             "budget": accounting})
            return result, status


def paper_fitness(labels):
    return lambda _, frame: signed(frame, labels)
