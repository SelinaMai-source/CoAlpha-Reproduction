"""Explicit dispatch for paper comparators and source-bound external predictions."""

from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .data import KEYS, MEMBER_SCOPE
from .llm import Client, Ledger, _env, validate_endpoint, APIConfig
from .snapshot import provider_identity
from .state import Blocked, file_hash, read


def catalog(root):
    return read(root/"configs/comparators.json")


def comparator_client(root, descriptor):
    prefix=descriptor["env_prefix"]
    names={k:prefix+"_"+k for k in ("BASE_URL","API_KEY","MODEL","INPUT_CNY_PER_M","CACHE_CNY_PER_M","OUTPUT_CNY_PER_M")}
    values,_=_env(root/".env.local",tuple(names.values()))
    cfg={k:values.get(name) for k,name in names.items()}
    if not cfg["BASE_URL"] or not cfg["API_KEY"] or not cfg["MODEL"]:
        raise Blocked("BLOCKED_EXTERNAL",f"Authorized comparator model configuration is missing ({prefix}_*)")
    compact=lambda name:re.sub(r"[^a-z0-9-]","",name.casefold())
    expected=compact(descriptor["expected_model"])
    actual=compact(cfg["MODEL"])
    compatible=actual==expected or actual.endswith("/"+expected) or (
        expected.replace("-","") in actual.replace("-","") and expected not in {"o3","gpt-4.1"})
    # Vendor version suffixes are accepted only for these exact model families.
    compatible |= (expected in {"o3","gpt-41"} and actual.startswith(expected+"-20"))
    if not compatible:
        raise Blocked("BLOCKED_EXTERNAL","Configured model does not match the paper comparator")
    validate_endpoint(cfg["BASE_URL"])
    try:
        price=tuple(Decimal(cfg[k]) for k in ("INPUT_CNY_PER_M","CACHE_CNY_PER_M","OUTPUT_CNY_PER_M"))
    except (TypeError,InvalidOperation):
        raise Blocked("BLOCKED_EXTERNAL","Authorized comparator price evidence is missing") from None
    if any(not x.is_finite() or x<0 for x in price) or price[1]>price[0]:
        raise ValueError("Invalid comparator price")
    cap=values.get("COALPHA_PAPER_BUDGET_CNY","180")
    total=values.get("COALPHA_TOTAL_BUDGET_CNY","200")
    ledger=Ledger(root/".local/billing.sqlite3",
                  {"total":int(Decimal(total)*1_000_000),"paper":int(Decimal(cap)*1_000_000)})
    result=Client(APIConfig(cfg["BASE_URL"].rstrip("/"),cfg["MODEL"],cfg["API_KEY"],pricing=price,
                            concurrency=1),ledger,"paper")
    result.require_reconciled=True
    return result


def load_official_scores(root,descriptor,model,dataset,horizon,manifest,spec,panel):
    folder=root/".local/official-comparators"/model/dataset/str(horizon)
    header=folder/"receipt.json"
    scores=folder/"predictions.parquet"
    if not header.is_file() or not scores.is_file():
        status="PUBLIC_INFORMATION_INCOMPLETE" if model=="AutoAlpha" else "BLOCKED_EXTERNAL"
        raise Blocked(status,descriptor["limitation"])
    info=read(header)
    keys={"upstream_commit":descriptor["pinned_commit"],"dataset":dataset,"horizon":horizon,
          "dataset_sha256":manifest["bars_sha256"],"provider_identity":manifest.get("provider_identity"),
          "prediction_sha256":file_hash(scores),"profile":"OFFICIAL_METHOD_OUTPUT"}
    if any(info.get(k)!=v for k,v in keys.items()) or not keys["provider_identity"]:
        raise Blocked("BLOCKED_DATA_IDENTITY","Official predictions are missing the matched upstream/data proof")
    if not info.get("workflow") or not info.get("folds"):
        raise Blocked("PUBLIC_INFORMATION_INCOMPLETE","Official prediction receipt lacks workflow and dated training folds")
    if not all(pd.Timestamp(x["last_mature_label"])<pd.Timestamp(x["first_prediction"]) for x in info["folds"]):
        raise Blocked("BLOCKED_DATA_IDENTITY","Official comparator training cutoff is not causal")
    frame=pd.read_parquet(scores)
    if set(frame)!=set(KEYS+["score"]) or frame.duplicated(KEYS).any() or not np.isfinite(frame.score).all():
        raise ValueError("Invalid official model prediction frame")
    if not frame.date.between(*spec["test"]).all() or frame.empty:
        raise ValueError("The official comparator uses a different test window")
    allowed=panel.features(scoped=True)
    eligible=pd.MultiIndex.from_frame(allowed.loc[allowed[MEMBER_SCOPE],KEYS])
    if not pd.MultiIndex.from_frame(frame[KEYS]).isin(eligible).all():
        raise Blocked("BLOCKED_DATA_IDENTITY","Official predictions contain ineligible stock-date rows")
    provider=Path(manifest["provider"])
    if provider_identity(provider,spec["universe"],spec["benchmark"],keys["provider_identity"]["through"])!=keys["provider_identity"]:
        raise Blocked("BLOCKED_DATA_IDENTITY","The original provider is no longer identical")
    return frame.sort_values(KEYS),info
