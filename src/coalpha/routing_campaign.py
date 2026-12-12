"""Resumable date-level discovery. Confirmation data are outside this interface."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import routing
from .factor import Sandbox
from .llm import settings
from .prompts import parse_json
from .state import Blocked, atomic, digest, file_hash, freeze, read, write

DEV_END = pd.Timestamp("2021-12-31")
LAYERS = {"flow_payoff": ["VI", "III"], "seal_payoff": ["VI", "III"],
          "input_stability": ["VI", "IV"]}
COLUMNS = {
    "flow_payoff": ("g_flow", "p_flow"),
    "seal_payoff": ("g_seal", "p_seal"),
    "input_stability": ("outside_reference_fraction", "normalized_location_shift"),
}
LEVELS = ("initial", "mutation", "crossover")
SIZES = (18, 16, 16)
MODEL = "deepseek-v4-pro"
BLOCK = 20
SEED = 35
SYSTEM = routing.SYSTEM + (
    " Do not use expert identifiers from any strategy, raw market records, external memory, seed outcomes, or dates. "
    "Express one economically interpretable hypothesis per proposal. Base inputs may already aggregate history and "
    "the maximum additional trailing lookback is specified by the input dictionary. Avoid retuning neighboring windows "
    "or using monotone transforms of another formula as proposed novelty. Do not replace missing source values with zero."
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def _definition(row, family, dictionary):
    spec = routing.definition(row, family, allowed=COLUMNS[family])
    max_base = max(dictionary[k]["history"] for k in spec.fields)
    if max_base + spec.window - 1 > 120:
        raise ValueError("Declared aggregate and formula history together exceed 120 sessions")
    return spec


def evidence(values, target, replicate=2000):
    """Annual held-forward association using only the requested mature development prefix."""
    df = values.merge(target, on="date", how="left", validate="one_to_one")
    rng = np.random.default_rng(SEED)
    records = []
    for year in (2020, 2021):
        a, b = pd.Timestamp(year, 1, 1), pd.Timestamp(year+1, 1, 1)
        prior = df.loc[df.date.ge(a - pd.DateOffset(years=3)) & df.date.lt(a)
                       & df.label_end_time.lt(a) & df.target_end.lt(a)].dropna(subset=["target", "value"])
        test = df.loc[df.date.between(a, b, inclusive="left") & df.label_end_time.lt(b) & df.target.notna()]
        coverage = float(test.value.notna().mean()) if len(test) else 0.
        test = test.dropna(subset=["value"])
        gate = routing.fit_gate(df, a)
        info = {"year": year, "training_dates": len(prior), "effective_dates": len(test),
                "nonoverlap_blocks": len(test) // BLOCK, "coverage": coverage}
        if gate is None or len(test) < 2 * BLOCK or coverage < .9:
            records.append(info | {"pass": False, "status": "NO_TRAINING" if gate is None else "MISSING_STATE"})
            continue
        high = test.value.mul(gate.direction).ge(gate.threshold).to_numpy()
        y = test.target.to_numpy()
        k = int(high.sum())
        reason = "NO_DISCRIMINATION"
        estimate, ci, spearman = None, None, None
        if min(len(y)-k, k) >= 20:
            estimate = float(y[high].mean()-y[~high].mean())
            s = test.value.mul(gate.direction).corr(test.target, method="spearman")
            spearman = float(s) if np.isfinite(s) else None
            reason = "DISCRIMINATION" if estimate > 0 and spearman is not None and spearman > 0 else reason
            starts = rng.integers(0, len(y) - BLOCK + 1, size=(replicate, int(np.ceil(len(y) / BLOCK))))
            index = (starts[...,None] + np.arange(BLOCK)).reshape(replicate,-1)[:, :len(y)]
            roles = high[index]
            n = roles.sum(axis=1)
            supported = (n > 0) & (n < len(y))
            sorted_y = y[index][supported]
            roles = roles[supported]
            n = n[supported]
            if len(n):
                boots = (sorted_y*roles).sum(axis=1)/n - (sorted_y*~roles).sum(axis=1)/(len(y)-n)
                ci = [float(t) for t in np.quantile(boots, [.025, .975])]
        records.append(info | {"direction": gate.direction, "threshold": gate.threshold,
                               "conditional_net_edge": gate.expected_edge,
                               "train_low": gate.low_dates, "train_high": gate.high_dates,
                               "train_label_end": gate.label_end_time, "high_dates": k, "low_dates": len(y)-k,
                               "high_mean": float(y[high].mean()) if k else None,
                               "low_mean": float(y[~high].mean()) if k < len(y) else None,
                               "rank_ic": spearman, "bucket_gap": estimate, "bucket_ci95": ci,
                               "status": reason, "pass": reason == "DISCRIMINATION"})
    return records


class Campaign:
    def __init__(self, credentials, out, prepared, scope, *, role, role_cap,
                 reference_amount, novelty=None):
        self.out = Path(out)
        self.prepared = Path(prepared)
        self.scope = scope
        self.reference_amount = reference_amount
        self.novelty = novelty
        info = read(self.prepared / "identity.json")
        for name in ("state", "target"):
            if file_hash(self.prepared / f"{name}.parquet") != info[f"{name}_sha256"]:
                raise ValueError("Discovery input does not match its receipt")
        state = pd.read_parquet(self.prepared / "state.parquet")
        self.target = pd.read_parquet(self.prepared / "target.parquet")
        if (info["end"] != str(DEV_END.date()) or state.date.max() > DEV_END
                or self.target.date.max() > DEV_END
                or self.target.label_end_time.dropna().max() >= DEV_END + pd.Timedelta(days=1)):
            raise ValueError("Discovery requires a physically truncated development snapshot")
        self.state = state
        self.fields = info["field_dictionary"]
        self.runtime = Sandbox(credentials)
        self.runtime.probe()
        self.client = settings(credentials, role, discover=False, role_cap=role_cap)
        if self.client.config.model != MODEL:
            raise Blocked("BLOCKED_API_IDENTITY", "The configured text model does not match the registered model")
        freeze(self.out / "input_identity.json", {"development_end": str(DEV_END.date()),
               "state_sha256": info["state_sha256"], "target_sha256": info["target_sha256"],
               "features": self.fields, "feedback": "development only", "max_proposals_per_batch": sum(SIZES)})

    def ask(self, key, body):
        path = self.out / "api" / f"{key}.json"
        if path.is_file():
            return read(path)
        started = utc()
        prompt = json.dumps(body, sort_keys=True, ensure_ascii=False)
        try:
            response, meta = self.client.chat(SYSTEM, prompt, [self.scope, key], temperature=.4,
                                             max_tokens=min(self.client.config.generation_max_tokens, 4096),
                                             json_mode=True)
        except Blocked as exc:
            freeze(self.out / "api_errors" / f"{key}-{digest([started])[:12]}.json", {
                   "request": key, "status": exc.status, "reason": exc.reason, "started": started,
                   "endpoint_id": digest([self.client.config.endpoint])[:16], "prompt_sha256": sha256(prompt.encode()).hexdigest()})
            raise
        record = {"request": key, "started": started, "finished": utc(),
                  "endpoint_id": digest([self.client.config.endpoint])[:16], "model_requested": MODEL,
                  "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                  "response_sha256": sha256(response["text"].encode()).hexdigest(), "receipt": meta,
                  "complete": response["complete"], "text": response["text"]}
        if meta.get("model") != MODEL or not meta.get("response_id"):
            write(path.with_suffix(".unverified.json"), record)
            raise Blocked("BLOCKED_API_IDENTITY", "The provider response lacks the registered model or response ID")
        freeze(path, record)
        return record

    def _parents(self, family, rows, operation):
        eligible = [r for r in rows if r["family"] == family and r["status"] == "NUMERIC_PIT_VALID"
                    and len(r.get("development", [])) == 2 and all(x["pass"] for x in r["development"])]
        eligible = sorted(eligible, key=lambda row: (
            -min(x["bucket_gap"] for x in row["development"]), row["id"]))
        count = 2 if operation == "crossover" else 1
        if operation == "initial" or len(eligible)<count:
            return [], "initial"
        return eligible[:count], operation

    def _proposal(self, family, rows, operation, count):
        parents, role = self._parents(family, rows, operation)
        fields = {k: self.fields[k] | {"clock": "previous confirmed session",
                                      "max_combined_history": 120} for k in COLUMNS[family]}
        data = {"purpose": "generate", "requested_count": count, "family": family, "operation": role,
                "history_rule": "prior calendar session observed data or fully matured historical cohort",
                "target": f"future 20 entry-session mean net cash-adjusted B minus A PnL normalized by a fixed {self.reference_amount} CNY reference; positive favors B",
                "fields": fields, "parents": [{"id": p["id"], "formula": p["definition"],
                                                "development": p["development"]} for p in parents],
                "diversity_feedback": [{"mechanism": p.get("mechanism"), "status": p["status"],
                                        "development": p.get("development")} for p in rows if p["family"]==family][-8:],
                "output": {"proposals": [{"code": "def factor(df): ...", "fields": ["field"], "window": 1,
                                          "mechanism": "plain economic hypothesis and intended sign"}]}}
        return data, parents, role

    def _evaluate(self, candidate, family, row):
        spec = _definition(candidate, family, self.fields)
        row.update({"ast_hash": spec.ast_hash, "mechanism": spec.mechanism, "definition": spec.registered(),
                    "code_sha256": sha256(spec.code.encode()).hexdigest(),
                    "dependency_sessions": max(self.fields[k]["history"] for k in spec.fields)+spec.window-1})
        vals, audit = routing.verified_values(self.runtime, spec, self.state[["date", *spec.fields]])
        path = self.out / "values" / f"{row['id']}.parquet"
        atomic(path, lambda f: vals.to_parquet(f,index=False))
        row.update({"status": "NUMERIC_PIT_VALID", "coverage": audit["missing_fraction"],
                    "values_sha256": file_hash(path), "development": evidence(vals, self.target)})

    def _read_proposals(self, payload):
        content = parse_json(payload["text"])
        if isinstance(content, dict):
            proposals = content.get("proposals", content.get("factors"))
            if proposals is None and {"code","fields","window","mechanism"} <= set(content):
                proposals = [content]
        else:
            proposals = content
        if not isinstance(proposals, list):
            raise ValueError("Invalid proposal envelope")
        return proposals

    def slot(self, key, candidate, family, parents, operation, request, previous):
        path = self.out / "trials" / f"{key}.json"
        if path.is_file():
            return read(path)
        row = {"id": key, "family": family, "layers": LAYERS[family], "parents": [x["id"] for x in parents],
               "intended_operation": operation, "request": request, "status": "GENERATED", "attempts": []}
        for attempt in (0,1):
            try:
                row["attempts"].append({"attempt": attempt, "payload": candidate})
                self._evaluate(candidate, family, row)
            except (ValueError, KeyError, TypeError, ArithmeticError, SyntaxError, AssertionError) as exc:
                reason = str(exc).splitlines()[0][:220] if str(exc) else type(exc).__name__
                row.update({"status": "REJECTED", "reason": reason})
                row["attempts"][-1]["reason"] = reason
                if not attempt:
                    body,_parents,role = self._proposal(family, previous, "initial", 1)
                    body |= {"purpose": "repair", "source": candidate, "validation_error": reason}
                    review = self.ask(f"{key}-repair", body)
                    try:
                        p = self._read_proposals(review)
                        candidate = p[0] if p else None
                    except (ValueError, TypeError):
                        candidate = None
                    continue
            break
        if row["status"] == "NUMERIC_PIT_VALID" and self.novelty:
            why = self.novelty(row)
            if why:
                row |= {"status": "DUPLICATE", "reason": why}
        if row["status"] == "NUMERIC_PIT_VALID":
            match = next((x["id"] for x in previous if x.get("ast_hash")==row.get("ast_hash")),None)
            if match:
                row |= {"status":"DUPLICATE","reason":"normalized AST already registered","duplicate_of":match}
        freeze(path,row)
        return row

    def _review(self, location, family, cards):
        audited = [p for p in cards if p["status"] == "NUMERIC_PIT_VALID"]
        if not audited:
            return
        payload = self.ask(f"{location}-independent-review", {
            "purpose": "independent logic review (no future performance)",
            "family": family, "dictionary": {key: self.fields[key] for key in COLUMNS[family]},
            "review": [{"id": r["id"], "definition": r["definition"]} for r in audited],
            "checks": ["declared columns and windows", "economic hypothesis", "time leakage", "mechanism duplication"],
            "output": {"reviews": [{"id": "candidate", "logic": "PASS or FLAG", "reason": "short reason"}]},
        })
        parsed = parse_json(payload["text"]) if payload["complete"] else {"reviews": []}
        if not isinstance(parsed, dict) or not isinstance(parsed.get("reviews"), list):
            parsed = {"reviews": []}
        freeze(self.out / "reviews" / f"{location}.json", {"request": payload["request"], "reviews": parsed["reviews"]})

    def batch(self, b):
        if b < 1:
            raise ValueError("Batch indexing begins at 1")
        older = [read(p) for p in sorted((self.out/"trials").glob("*.json")) if int(p.stem.split("-")[0][1:]) < b]
        all_rows=[]
        families=list(COLUMNS)
        for phase,(intended,n) in enumerate(zip(LEVELS,SIZES,strict=True)):
            prior = older + all_rows
            groups = {name: n//len(families) + (i<n%len(families))
                      for i,name in enumerate(families)}
            # Each request gets two to three independently specified hypotheses.
            jobs = []
            for j,(family,num) in enumerate(groups.items()):
                for offset in range(0,num,3):
                    size=min(3,num-offset)
                    prefix=f"b{b:05d}-g{phase}-{j}-{offset}"
                    body,parents,role=self._proposal(family,prior,intended,size)
                    jobs.append((family,size,prefix,body,parents,role))
            def request(job):
                try:
                    return self.ask(job[2]+"-generate", job[3]), None
                except Blocked as exc:
                    return None, exc

            with ThreadPoolExecutor(max_workers=self.client.config.concurrency) as pool:
                replies = list(pool.map(request, jobs))
            blockers = []
            now=[]
            for (family,count,prefix,body,parents,role),(payload,error) in zip(jobs,replies,strict=True):
                if error is not None:
                    blockers.append(error)
                    continue
                try:
                    candidates=self._read_proposals(payload)
                except (ValueError,TypeError):
                    candidates=[]
                accepted=[]
                for i in range(count):
                    candidate=candidates[i] if i<len(candidates) else None
                    key=f"{prefix}-{i}"
                    freeze(self.out/"received"/f"{key}.json", {"id":key,"payload":candidate,
                           "family":family,"parents":[p["id"] for p in parents],
                           "intended_operation":role,"request":payload["request"]})
                    try:
                        item=self.slot(key,candidate,family,parents,role,payload["request"],prior+now)
                    except Blocked as exc:
                        blockers.append(exc)
                        continue
                    now.append(item)
                    accepted.append(item)
                if len(accepted)==count:
                    try:
                        self._review(prefix,family,accepted)
                    except Blocked as exc:
                        blockers.append(exc)
                    except (ValueError, TypeError):
                        freeze(self.out/"reviews"/f"{prefix}.json", {"status": "REVIEW_SCHEMA_INVALID"})
            if blockers:
                raise blockers[0]
            all_rows += now
        freeze(self.out/"batches"/f"{b:05d}.json", {"batch":b,"trials":[r["id"] for r in all_rows]})
        return all_rows


def main():
    from argparse import ArgumentParser
    from collections import Counter

    from .state import lock

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--credentials-root", type=Path, default=Path.cwd())
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--reference-amount", type=float, required=True)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    if args.batch < 1 or not np.isfinite(args.reference_amount) or args.reference_amount <= 0:
        parser.error("Use a positive normalization amount and batch index")
    try:
        with lock(args.checkpoint / "run.lock"):
            campaign = Campaign(args.credentials_root, args.checkpoint, args.development, args.scope,
                                role="routing_campaign", role_cap=("COALPHA_ROUTING_BUDGET_CNY", 20),
                                reference_amount=args.reference_amount)
            rows = campaign.batch(args.batch)
    except Blocked as exc:
        print(f"{exc.status}: {exc.reason}")
        return 4
    print(dict(Counter(r["status"] for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
