"""Paper datasets, rolling prediction, independent assessment and Qlib accounts."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from .contracts import SCHEMA_VERSION, TaskSpec, bind_run, framework_identity
from .data import KEYS, OHLCV, paper_panel
from .deep import DEEP_MODELS, WINDOW, DeepRegressor
from .factor import Factor, Sandbox
from .fitness import metrics
from .llm import reference_settings, settings
from .prompts import CONTRACT_VERSION, Prompts
from .search import Search, paper_fitness
from .state import Blocked, atomic, digest, file_hash, freeze, lock, read, write


def dataset_spec(root, dataset):
    try:
        return read(root / "configs/datasets.json")[dataset]
    except KeyError:
        raise ValueError(f"Unknown dataset: {dataset}") from None


def qlib(root, out, mode, provider, spec, start, end, output, **flags):
    binary = root / ".local/qlib-env/bin/python"
    if not binary.exists():
        raise Blocked("BLOCKED_QLIB", "Install the isolated Qlib environment")
    if not (provider / "calendars/day.txt").is_file():
        raise Blocked("BLOCKED_DATA", "Qlib provider calendar is unavailable")
    command = [str(binary), str(Path(__file__).with_name("qlib_bridge.py")), mode,
               "--provider", str(provider), "--region", spec["region"], "--universe", spec["universe"],
               "--start", start, "--end", end, "--output", str(output)]
    for name, value in flags.items():
        command.extend(["--" + name, str(value)])
    out.mkdir(parents=True, exist_ok=True)
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "1", "MPLCONFIGDIR": str(root / ".local/matplotlib"),
           "TMPDIR": str(root / ".local/downloads")}
    with (out / f"qlib-{mode}.log").open("ab") as logs:
        run = subprocess.run(command, stdout=logs, stderr=logs, env=env, timeout=3600, check=False)
    if run.returncode:
        raise Blocked("BLOCKED_QLIB", f"Qlib {mode} failed. Inspect the local Qlib log.")


def prepare(root, profile, dataset, provider, *, source, exact=False, update=False, through=None):
    spec = dataset_spec(root, dataset)
    path = root / ".local/data" / profile / dataset
    path.mkdir(parents=True, exist_ok=True)
    out = path / "bars.parquet"
    calendar = out.with_suffix(".calendar.parquet")
    fetch_start = str((pd.Timestamp(spec["train"][0]) - pd.DateOffset(years=5)).date())
    fetch_end = str((pd.Timestamp(spec["test"][1]) + pd.Timedelta(days=100)).date())
    previous = read(path / "manifest.json") if (path / "manifest.json").exists() else None
    if out.exists() and previous and not update:
        return previous
    if through:
        newest = pd.Timestamp(through)
        if newest > pd.Timestamp.now(tz="UTC").tz_localize(None).normalize():
            raise ValueError("Requested provider update exceeds the current date")
        fetch_end = max(fetch_end, str(newest.date()))
    append_from = None
    if update and previous and previous.get("provider") == str(provider):
        try:
            old_bars, old_calendar, _ = data_files(root, profile, dataset)
        except ValueError:
            old_bars = None
        if old_bars is not None:
            provider_days = (provider / "calendars/day.txt").read_text().splitlines()
            observed_end = min(pd.Timestamp(fetch_end), pd.Timestamp(provider_days[-1]))
            last = pd.Timestamp(previous["coverage"][1])
            if observed_end <= last:
                return previous
            append_from = last + pd.Timedelta(days=1)
            fetch_start = str(append_from.date())
    staged = path / "bars-pending.parquet"
    qlib(root, path, "export", provider, spec, fetch_start, fetch_end, staged)
    stocks = pd.read_parquet(staged)
    days = pd.read_parquet(staged.with_suffix(".calendar.parquet")).date
    if append_from is not None:
        stocks = pd.concat([pd.read_parquet(old_bars), stocks], ignore_index=True)
        days = pd.concat([pd.read_parquet(old_calendar).date, days], ignore_index=True)
        if stocks.duplicated(KEYS).any() or not days.is_unique:
            raise ValueError("Incremental market data overlaps the frozen history")
    if stocks.empty or not stocks.member.any():
        raise Blocked("BLOCKED_DATA", "No point-in-time universe coverage")
    date_first, date_last = days.min(), days.max()
    if date_first > pd.Timestamp(spec["train"][0]) + pd.Timedelta(days=15) or date_last < pd.Timestamp(spec["test"][1]):
        raise Blocked("COVERAGE_INSUFFICIENT", "Trading calendar does not cover the paper split")
    for split in ("train", "validation", "test"):
        first, last = spec[split]
        part = stocks.loc[stocks.member & stocks.date.between(first, last)]
        if part.date.nunique() < 100:
            raise Blocked("COVERAGE_INSUFFICIENT", f"Historical membership or quotes are short in {split}")
    atomic(out, lambda temp: stocks.to_parquet(temp, index=False))
    atomic(calendar, lambda temp: days.to_frame().to_parquet(temp, index=False))
    staged.with_suffix(".calendar.parquet").unlink()
    staged.unlink()
    train_cut = pd.Timestamp(spec["train"][1])
    development = path / "development.parquet"
    dev_days = development.with_suffix(".calendar.parquet")
    if append_from is None:
        atomic(development, lambda temp: stocks.loc[stocks.date.le(train_cut)].to_parquet(temp, index=False))
        atomic(dev_days, lambda temp: days.loc[days.le(train_cut)].to_frame().to_parquet(temp, index=False))
    provenance_path = provider / "provenance.json"
    provenance = read(provenance_path) if provenance_path.is_file() else {}
    if exact and provenance.get("classification") == "PROJECT_EXTENSION":
        raise ValueError("The alternative provider does not match the original data")
    manifest = {
        "dataset": dataset, "source": source,
        "status": "PIT_PUBLICATION_UNVERIFIED" if provenance.get("member_availability") else "HISTORICAL_MEMBERSHIP",
        "classification": "paper_specified" if exact else "PROJECT_EXTENSION",
        "provider_provenance_sha256": file_hash(provenance_path) if provenance else None,
        "member_availability": provenance.get("member_availability", "Provider historical membership intervals"),
        "exact_source_asserted": bool(exact), "provider": str(provider),
        "prepared_utc": datetime.now(timezone.utc).isoformat(), "calendar_sha256": file_hash(calendar),
        "bars_sha256": file_hash(out), "universe": spec["universe"],
        "development_sha256": file_hash(development), "development_calendar_sha256": file_hash(dev_days),
        "membership_sha256": file_hash(provider / f"instruments/{spec['universe']}.txt"),
        "source_fields": list(stocks), "rows": len(stocks), "names": int(stocks.instrument_id.nunique()),
        "coverage": [str(date_first.date()), str(date_last.date())],
        "adjustment": "Provider OHLCV and factor; provider provenance retained",
        "missing": stocks[OHLCV].isna().sum().to_dict(),
    }
    if "quote_missing" in stocks:
        paused = stocks.paused.eq(True).fillna(False)
        manifest["member_quote_coverage"] = {
            "member_rows": int(stocks.member.sum()),
            "known_pauses": int((stocks.member & paused).sum()),
            "missing_quotes_excluding_known_pauses": int((stocks.member & stocks.quote_missing & ~paused).sum()),
        }
    write(path / "manifest.json", manifest)
    return manifest


def data_files(root, profile, dataset):
    path = root / ".local/data" / profile / dataset
    if not (path / "manifest.json").is_file():
        raise Blocked("BLOCKED_DATA", f"Prepare historical source and membership for {dataset}")
    manifest = read(path / "manifest.json")
    prices = path / "bars.parquet"
    calendar = prices.with_suffix(".calendar.parquet")
    if file_hash(prices) != manifest["bars_sha256"] or file_hash(calendar) != manifest["calendar_sha256"]:
        raise ValueError("Data hash changed since preparation")
    return prices, calendar, manifest


def get_panel(root, profile, dataset, horizon, *, development_only=False):
    if development_only:
        base = root / ".local/data" / profile / dataset
        if not (base / "manifest.json").is_file():
            raise Blocked("BLOCKED_DATA", f"Prepare historical source and membership for {dataset}")
        manifest = read(base / "manifest.json")
        prices, calendar = base / "development.parquet", base / "development.calendar.parquet"
        if (file_hash(prices) != manifest["development_sha256"] or
                file_hash(calendar) != manifest["development_calendar_sha256"]):
            raise ValueError("Development data hash changed since preparation")
    else:
        prices, calendar, manifest = data_files(root, profile, dataset)
    days = pd.read_parquet(calendar).date
    return paper_panel(pd.read_parquet(prices), days, horizon), days, manifest


def model(name):
    if name in DEEP_MODELS:
        return DeepRegressor(name)
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.neural_network import MLPRegressor

    if name == "LightGBM":
        return LGBMRegressor(learning_rate=.0001, num_leaves=32, max_depth=12, reg_alpha=1, reg_lambda=1,
                             n_estimators=1000, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1,
                             random_state=34, n_jobs=2, verbosity=-1)
    if name == "LibraryLightGBM":
        return LGBMRegressor(learning_rate=.02, num_leaves=24, max_depth=8, n_estimators=120,
                             random_state=34, n_jobs=4, verbosity=-1)
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=100, subsample=1., colsample_bytree=1., random_state=34, n_jobs=2)
    if name == "CatBoost":
        try:
            from catboost import CatBoostRegressor
        except ImportError:
            raise Blocked("BLOCKED_COMPARATOR", "CatBoost dependency was unavailable") from None
        return CatBoostRegressor(iterations=500, verbose=False, thread_count=2, random_seed=34, allow_writing_files=False)
    constructors = {
        "Ridge": lambda: Ridge(alpha=10), "Linear": LinearRegression,
        "RandomForest": lambda: RandomForestRegressor(n_estimators=32, max_depth=8, min_samples_leaf=15,
                                                        random_state=34, n_jobs=4),
        "Adaboost": lambda: AdaBoostRegressor(n_estimators=20, random_state=34),
        "MLP": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=20, batch_size=2048,
                                               early_stopping=False, random_state=34),
    }
    if name not in constructors:
        raise Blocked("BLOCKED_COMPARATOR", f"Known compatible implementation is missing for {name}")
    return constructors[name]()


def rolling(frame, calendar, spec, columns, *, estimator, step=126, checkpoint=None, identity=None):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sessions = pd.DatetimeIndex(calendar)
    train_start = int(sessions.searchsorted(pd.Timestamp(spec["train"][0])))
    train_stop = int(sessions.searchsorted(pd.Timestamp(spec["train"][1]), side="right"))
    start, end = pd.Timestamp(spec["test"][0]), pd.Timestamp(spec["test"][1])
    evaluation = sessions[(sessions >= start) & (sessions <= end)]
    out = []
    if checkpoint:
        freeze(checkpoint / "identity.json", {"identity": identity, "estimator": estimator,
                                               "features": columns, "step": step, "split": spec})
    for offset in range(0, len(evaluation), step):
        window = evaluation[offset:offset + step]
        first, last = window[0], window[-1]
        prior = frame.loc[frame.valid & frame.matured_at.lt(first)]
        eligible_days = sessions[train_start + offset:train_stop + offset]
        fit = prior.loc[prior.date.isin(eligible_days)]
        test = frame.loc[frame.date.between(first, last)]
        if len(fit) < 20 or test.empty or not fit[columns].notna().any().any():
            raise Blocked("COVERAGE_INSUFFICIENT", "Rolling fold lacks mature labels or coverage")
        file = checkpoint / f"fold-{offset:05d}.parquet" if checkpoint else None
        if file and file.exists():
            saved = pd.read_parquet(file)
            pd.testing.assert_frame_equal(saved[KEYS], test[KEYS].reset_index(drop=True), check_exact=True)
            if not np.isfinite(saved.score).all():
                raise ValueError("Rolling fold predictions are nonfinite")
            out.append(saved)
            continue
        transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        reg = model(estimator)
        reg.fit(transform.fit_transform(fit[columns]), fit.target)
        scored = test[KEYS].assign(score=reg.predict(transform.transform(test[columns]))).reset_index(drop=True)
        if not np.isfinite(scored.score).all():
            raise ValueError("Rolling fold predictions are nonfinite")
        if file:
            atomic(file, lambda staged: scored.to_parquet(staged, index=False))
        out.append(scored)
    if not out:
        raise Blocked("COVERAGE_INSUFFICIENT", "No test sessions")
    return pd.concat(out, ignore_index=True)


def paper_task(profile, horizon):
    return TaskSpec(
        "paper_reference" if profile == "paper_reference" else "method_reproduction",
        {k: {"meaning": f"adjusted daily {k}", "unit": "adjusted shares" if k == "volume" else
             "provider-adjusted local currency per share", "visible_at": "signal day D after close",
             "history": 1, "role": "STOCK_INPUT"} for k in OHLCV},
        {"role": "STOCK_FORWARD_RETURN", "meaning": "open[D+1+h] / open[D+1] - 1", "horizon": horizon,
         "costs": "gross target; Qlib account deducts execution costs separately",
         "normalization": "stock open-price ratio", "maturity": "after the exit open is observed"},
        ["Panel is keyed by date and instrument_id. Search uses only mature train labels.",
         "Calendar sessions determine entry and exit."],
        ["A causal factor may predict cross-sectional differences in the target."])


def search_paper(root, profile, dataset, horizon, run_id, tuning=None, *, parent_run_id=None,
                 validation=False):
    out = root / ".local/runs" / profile / run_id
    base = read(root / "configs/profiles.json")[profile] | {
        "hierarchy": True, "evolution": True, "adaptive": True, "diversified": True,
    }
    spec = dataset_spec(root, dataset)
    config = base | (tuning or {})
    if dataset == "SP500":
        config["floors"] = [row[:-1] + [.012] for row in config["floors"]]
    if (out / "run_manifest.json").is_file() and not (out / "identity.json").is_file():
        raise Blocked("RUN_IDENTITY_MISMATCH", "Legacy checkpoint is read-only. Assign a new run ID with a parent.")
    client = reference_settings(root) if profile == "paper_reference" else settings(root, "paper", discover=False)
    client.require_reconciled = True
    if validation:
        client.validation_scope = run_id
    sandbox = Sandbox(root)
    sandbox.probe()
    data, _, manifest = get_panel(root, profile, dataset, horizon, development_only=True)
    if profile == "paper_reference" and not manifest.get("exact_source_asserted"):
        raise Blocked("BLOCKED_DATA", "Reference profile requires verified original data provenance")
    cfg = config | {"dataset": dataset, "horizon": horizon, "model": client.config.model,
                    "prompt_contract": CONTRACT_VERSION, "json_mode": profile == "deepseek_reproduction",
                    "generation_max_tokens": min(config["generation_max_tokens"], client.config.generation_max_tokens),
                    "generation_batch_size": min(config["generation_batch_size"], client.config.generation_batch_size),
                    "reasoning_effort": client.config.reasoning_effort, "minimal_live_validation": validation}
    task = paper_task(profile, horizon)
    input_hashes = {k: manifest[k] for k in ("development_sha256", "development_calendar_sha256")}
    identity = bind_run(out / "identity.json", task=task, framework=framework_identity(root),
                        data=input_hashes, config=cfg, parent=parent_run_id,
                        model={"requested": client.config.model, "gateway_id": digest(client.config.endpoint),
                               "evidence_scope": "gateway acknowledgement"})
    cfg["run_identity"] = identity
    labels = data.known(*spec["train"], asof=pd.Timestamp(spec["train"][1]) + pd.Timedelta(days=1))
    prompts = Prompts(root, OHLCV, horizon, "Paper profile: use STOCK_CROSS_SECTIONAL and clock=close.")
    return Search(out, client, prompts, sandbox, {"stock": data.features()}, paper_fitness(labels), cfg,
                  task_spec=task).execute(profile)


def evaluate(root, profile, dataset, horizon, run_id, estimator="LightGBM", *, allow_partial=False,
             comparator=None):
    started = time.monotonic()
    out = root / ".local/runs" / profile / run_id
    panel, calendar, provenance = get_panel(root, profile, dataset, horizon)
    spec = dataset_spec(root, dataset)
    if profile == "paper_reference" and not provenance.get("exact_source_asserted"):
        raise Blocked("BLOCKED_DATA", "Reference profile requires verified original data provenance")
    bars = panel.inputs
    features = bars[KEYS].copy()
    if "member" in bars:
        features["member"] = bars.member
        if "quote_missing" in bars:
            features["member"] &= ~bars.quote_missing & ~bars.paused.fillna(True)
    columns = []
    if not comparator:
        status = read(out / "status.json")
        if status["status"] != "COMPLETE" and not allow_partial:
            raise Blocked(status["status"], "Use explicit partial evaluation for interrupted search")
        if not (out / "identity.json").is_file():
            raise Blocked("RUN_IDENTITY_MISMATCH", "Legacy factor pool is forensic evidence only")
        bound = read(out / "identity.json")
        if (bound["framework"] != framework_identity(root) or bound["config"]["horizon"] != horizon
                or bound["config"]["dataset"] != dataset):
            raise Blocked("RUN_IDENTITY_MISMATCH", "Prediction must use the frozen framework, dataset and horizon")
        pool = read(out / "candidate_pool.json")
        if any(x.get("review_status") != "REVIEW_PASSED" or x.get("task_hash") != bound["task_hash"] for x in pool):
            raise Blocked("LOGIC_UNVERIFIED", "Frozen pool contains missing or unbound reviews")
        if not pool or (len(pool) < 20 and not allow_partial):
            raise Blocked("INSUFFICIENT_FACTOR_POOL", "Twenty frozen factors are required for a full paper row")
        freeze(out / "evaluation" / "factor_freeze.json", pool)
        runner = Sandbox(root)
        runner.probe()
        inputs = panel.features(spec["test"][1])
        for item in pool:
            factor = Factor.from_dict(item)
            name = item["factor_id"]
            values = runner.compute(factor, inputs).rename(columns={"value": name})
            values[name] *= item["direction"]
            columns.append(name)
            features = features.merge(values, on=KEYS, how="left", validate="one_to_one")
    elif comparator in {"Alpha158", "Alpha360"}:
        output = out / f"{comparator}.parquet"
        method = Path(provenance["provider"])
        qlib(root, out, "features", method, spec, spec["train"][0], spec["test"][1], output, model=comparator)
        factors = pd.read_parquet(output)
        columns = [col for col in factors if col not in KEYS]
        features = features.merge(factors, on=KEYS, how="left", validate="one_to_one")
    elif comparator in DEEP_MODELS:
        ordered = bars.sort_values(["instrument_id", "date"])
        groups = ordered.groupby("instrument_id", sort=False)[OHLCV]
        lagged = [groups.shift(lag).astype("float32").add_suffix(f"_lag{lag}") for lag in range(WINDOW-1, -1, -1)]
        joined = pd.concat(lagged, axis=1)
        columns = list(joined)
        features = pd.concat([features, joined.reindex(features.index)], axis=1)
    else:
        features[OHLCV] = bars[OHLCV]
        columns = OHLCV
    if "member" in features:
        features = features.loc[features.member]
    sample = features.merge(panel.labels, on=KEYS, how="inner", validate="one_to_one")
    dest = out / "evaluation" / f"{comparator or 'CogAlpha'}-{estimator}"
    identity = digest([provenance["bars_sha256"], provenance["calendar_sha256"], horizon, comparator, columns,
                       framework_identity(root), file_hash(out / "candidate_pool.json") if not comparator else None])
    step = read(root / "configs/profiles.json")[profile]["rolling_step"]
    scores = rolling(sample, calendar, spec, columns, estimator=estimator, step=step,
                     checkpoint=dest / "folds", identity=identity)
    score_path = dest / "predictions.parquet"
    atomic(score_path, lambda path: scores.to_parquet(path, index=False))
    final = scores.merge(sample[KEYS + ["target", "valid"]], on=KEYS, validate="one_to_one")
    measured = metrics(final.loc[final.valid].rename(columns={"score": "value"}), with_mi=False)
    output = dest / "qlib_returns.parquet"
    try:
        qlib(root, dest, "backtest", Path(provenance["provider"]), spec, *spec["test"], output,
             input=score_path, benchmark=spec["benchmark"])
        ret = pd.read_parquet(output)
        net = (ret["return"] - ret["bench"] - ret["cost"]).dropna()
        deviation = net.std(ddof=1)
        measured |= {"aer": float(net.mean() * 252), "ir": float(net.mean() / deviation * np.sqrt(252))
                     if np.isfinite(deviation) and deviation > 0 else None}
    except Blocked as error:
        measured |= {"aer": None, "ir": None, "account_status": error.status, "account_reason": error.reason}
    report = {"measured": measured, "dataset": dataset, "horizon": horizon, "model": estimator,
              "classification": provenance.get("classification", "PROJECT_EXTENSION"),
              "comparator_input": ("published Qlib feature loader with fixed 120-tree LightGBM" if comparator in {"Alpha158", "Alpha360"}
                                  else "10 sessions of OHLCV and fixed CPU model" if comparator in DEEP_MODELS
                                  else "OHLCV with fixed standard model" if comparator else None),
              "comparator": comparator, "pool_size": len(columns), "partial": allow_partial,
              "dataset_sha256": provenance["bars_sha256"], "score_sha256": file_hash(score_path),
              "elapsed_seconds": round(time.monotonic() - started, 2)}
    write(dest / "metrics.json", report)
    return report


def run_matrix(root, profile, experiment, run_id, *, parent_run_id=None):
    table = root / "docs/reproduction_matrix.csv"
    with table.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    base = root / ".local/runs" / profile
    directory = base / f"{run_id}-matrix"
    identity = directory / "identity.json"
    with lock(directory / "run.lock"):
        old_paths = [base / f"{run_id}-{row['experiment_id']}" for row in rows]
        if not identity.is_file() and (any(path.exists() for path in old_paths)
                                      or any(base.glob(f"{run_id}-search-*"))):
            raise Blocked("RUN_IDENTITY_MISMATCH", "Legacy matrix is read-only. Use a new matrix run ID with a parent.")
        snapshot = {"schema_version": SCHEMA_VERSION, "framework": framework_identity(root),
                    "matrix_sha256": file_hash(table), "profile_sha256": file_hash(root/"configs/profiles.json"),
                    "datasets_sha256": file_hash(root/"configs/datasets.json"),
                    "profile": profile, "parent_run_id": parent_run_id}
        if identity.is_file() and read(identity) != snapshot:
            raise Blocked("RUN_IDENTITY_MISMATCH", "Matrix config or framework changed. Use a new run ID.")
        freeze(identity, snapshot)
        return _run_matrix(root, profile, experiment, run_id, parent_run_id, rows)


def _run_matrix(root, profile, experiment, run_id, parent_run_id, rows):
    if experiment == "all":
        prime = next(row for row in rows if row["experiment_id"] == "T1-22")
        targets = [prime, *(row for row in rows if row is not prime)]
    else:
        targets = [row for row in rows if row["experiment_id"] == experiment]
        if not targets:
            raise ValueError("Unknown paper experiment ID")
    results = {}
    request_settings = {}
    if profile == "deepseek_reproduction":
        try:
            api = settings(root, "paper", discover=False).config
            if api.generation_max_tokens != 4096:
                request_settings["generation_max_tokens"] = min(4096, api.generation_max_tokens)
            if api.generation_batch_size != 6:
                request_settings["generation_batch_size"] = api.generation_batch_size
            if api.reasoning_effort is not None:
                request_settings["reasoning_effort"] = api.reasoning_effort
        except Blocked:
            pass
    for row in targets:
        group = row["experiment_id"]
        dataset, horizon = row["dataset"], int(row["horizon"])
        run = f"{run_id}-{group}"
        method = row["model"]
        dest = root / ".local/runs" / profile / run / "matrix_status.json"
        try:
            if row["kind"] == "comparator":
                if method not in {"Linear", "MLP", "RandomForest", "LightGBM", "XGBoost", "CatBoost", "Adaboost",
                                  "Alpha158", "Alpha360", *DEEP_MODELS}:
                    raise Blocked("BLOCKED_COMPARATOR", f"Independent runner or model required for {method}")
                evaluation = evaluate(root, profile, dataset, horizon, run,
                                      "LibraryLightGBM" if method in {"Alpha158", "Alpha360"} else method,
                                      comparator=method)
            else:
                if row["kind"] == "illustration":
                    raise Blocked("BLOCKED_ARTIFACT", "Original candidate history was not released")
                tuning = json.loads(row["tuning"] or "{}")
                defaults = read(root / "configs/profiles.json")[profile] | {
                    "hierarchy": True, "evolution": True, "adaptive": True, "diversified": True,
                }
                search_settings = defaults | tuning | request_settings
                identity = digest([dataset, horizon, search_settings, CONTRACT_VERSION, framework_identity(root)])[:20]
                search_id = f"{run_id[:64]}-search-{identity}"
                _, status = search_paper(root, profile, dataset, horizon, search_id, tuning, parent_run_id=parent_run_id)
                if status != "COMPLETE":
                    raise Blocked(status, f"Search checkpoint: {search_id}")
                evaluation = evaluate(root, profile, dataset, horizon, search_id, method)
            results[group] = {"status": "COMPLETE" if evaluation["measured"].get("account_status") is None
                              else "PREDICTION_COMPLETE_ACCOUNT_BLOCKED", "actual": evaluation, "paper": row}
        except Blocked as error:
            results[group] = {"status": error.status, "reason": error.reason, "paper": row}
        write(dest, results[group])
    return results
