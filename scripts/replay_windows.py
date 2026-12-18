from coalpha.factor import Sandbox, Factor
from coalpha.paper import get_panel
from coalpha.fitness import signed
from coalpha.state import read, write
from coalpha.contracts import source_hash
from dataclasses import replace
from pathlib import Path
import pandas as pd
import argparse

parser = argparse.ArgumentParser(
    description="Recheck finite-window rejections in the historical development snapshot"
)
parser.add_argument("trials", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
panel = get_panel(root, "deepseek_reproduction", "CSI300", 10, development_only=True)[0]
frame = panel.features(scoped=True)
labels = panel.known("2011-01-01", "2019-12-31", asof=pd.Timestamp("2020-01-01"))
sandbox = Sandbox(root)
sandbox.probe()
out = []
for f in sorted(args.trials.glob("*.json")):
    d = read(f)
    if d.get("reason") != "Actual dependency exceeds the declared window":
        continue
    spec = Factor.from_dict(d["candidate"])
    for w in (
        [60, 65]
        if source_hash(spec.code)
        == "6648385c3e9f892320feb3f26b93c0a2949a2b66e04be8cfa0c19b0442179b43"
        else [spec.window]
    ):
        item = {
            "original_trial": d["factor_id"],
            "source_sha256": source_hash(spec.code),
            "declared": spec.window,
            "tested": w,
            "status": "UNVERIFIED",
            "classification": "HISTORICAL_NUMERIC_DIAGNOSTIC_ONLY",
        }
        try:
            values, cov = sandbox.validate_values(
                replace(spec, window=w), frame, enforce_window=True
            )
            item.update(status="NUMERIC_VALID", coverage=cov, **signed(values, labels, use_mi=True))
        except ValueError as ex:
            item.update(status="NUMERIC_REJECTED", reason=str(ex)[:150])
        print(w, item["status"], item.get("reason", ""), flush=True)
        out.append(item)
if not out:
    raise ValueError("No matching rejection records")
write(args.output, out)
