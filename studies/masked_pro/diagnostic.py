"""Local comparison of the actual implementation with its documented expression."""

from pathlib import Path

import numpy as np
import pandas as pd

from coalpha.parallel_checks import PanelSandbox
from coalpha.state import file_hash, freeze, read
from .__main__ import panel
from .panel import FIELDS, KEYS, ROOT, WORK, require
from .score import validate


def diagnostic():
    frozen = read(WORK / "frozen.json")
    exclusions = read(Path(__file__).with_name("evidence") / "semantic_exclusions.json")
    (record,) = [x for x in frozen["outcomes"] if x["definition_hash"] in exclusions]
    key = record["id"]
    require(
        key not in frozen["selected"] and record["reason"] == "manual_exclusion",
        "Not diagnostic",
    )
    (source,) = (WORK / "agents").glob(f"*/trials/{key}.json")
    spec = validate(source, read(source))
    out = WORK / "diagnostics"
    out.mkdir(exist_ok=True)
    path = out / (key + ".parquet")
    df = panel("A", training=False)
    if not path.exists():
        values = PanelSandbox(ROOT).compute(
            spec, df[KEYS + list(FIELDS["A"])].assign(scope_member=True)
        )
        values[KEYS + ["value"]].to_parquet(path, index=False)
        path.chmod(0o400)
    values = pd.read_parquet(path)
    pd.testing.assert_frame_equal(values[KEYS], df[KEYS], check_exact=True)
    u = df.upper_60 / (1 + df.turnover_20.clip(lower=0))
    d = df.lower_60 / (1 + df.turnover_20.clip(lower=0))
    v = df.volatility_5 / (1 + df.volatility_20.clip(lower=0))
    require(
        np.allclose(values.value, u * (1 + v) - d, rtol=1e-12, atol=1e-12, equal_nan=True),
        "Definition mismatch",
    )
    changes = int(
        (~np.isclose(values.value, u * v - d, rtol=1e-12, atol=1e-12, equal_nan=True)).sum()
    )
    manifest = out / "manifest.json"
    freeze(
        manifest,
        {
            "diagnostic_only": True,
            "orientation": "raw",
            "definition_hash": record["definition_hash"],
            "files": {path.name: file_hash(path)},
            "rows": len(values),
            "nonmissing": int(values.value.notna().sum()),
            "differs_from_docstring": changes,
        },
    )
    manifest.chmod(0o400)
    print(read(manifest))


if __name__ == "__main__":
    diagnostic()
