"""Parallel independent time checks for large instrument histories.

All cuts run in separate network-free workers. Each worker sees only its own
history. Never share a worker with the full history and a truncated prefix.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .data import KEYS, MEMBER_SCOPE, coverage
from .factor import Sandbox


class PanelSandbox(Sandbox):
    """Reuse immutable input slices for one run. Numerical outputs are never cached."""

    def __init__(self, root, *, workers=6):
        super().__init__(root, timeout=300, memory_gib=12)
        self.workers = workers
        self._source = None

    def _prepare(self, frame):
        if self._source is frame:
            if not frame.equals(self._original):
                raise ValueError("The live input frame changed after validation started")
            return
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate panel keys")
        data = frame.sort_values(KEYS).reset_index(drop=True)
        days = data.date.drop_duplicates().reset_index(drop=True)
        if len(days) < 6:
            raise ValueError("Too few dates to check temporal stability")
        self._cuts = []
        for f in (0.40, 0.75):
            pos = int(len(days) * f)
            cut = days.iloc[pos]
            prefix = data.iloc[: data.date.searchsorted(cut, side="right")]
            # Negative trailing observation count, in original key order.
            trailing = prefix.groupby("instrument_id", sort=False).cumcount(ascending=False)
            changed = data.copy()
            future = data.date.gt(cut)
            for name in data.columns:
                if name in KEYS + [MEMBER_SCOPE]:
                    continue
                col = data[name]
                if pd.api.types.is_bool_dtype(col):
                    changed.loc[future, name] = ~col[future]
                elif pd.api.types.is_numeric_dtype(col):
                    multiplier = 2 if pd.api.types.is_integer_dtype(col) else 1.31
                    changed.loc[future, name] = (col[future] * multiplier + 1).astype(col.dtype)
            self._cuts.append((pos, cut, prefix, trailing, changed))
        self._data = data
        self._original = frame.copy(deep=True)
        self._source = frame

    def validate_values(self, spec, frame, *, max_missing=0.30, enforce_window=False):
        if spec.stock_scope != "instrument" or MEMBER_SCOPE not in frame:
            return super().validate_values(
                spec, frame, max_missing=max_missing, enforce_window=enforce_window
            )
        tree, name = spec.validate(set(frame) - set(KEYS) - {MEMBER_SCOPE})
        import ast

        if any(
            isinstance(node, ast.Attribute) and node.attr in {"apply", "applymap", "map"}
            for node in ast.walk(tree)
        ):
            raise ValueError(
                "Use vectorized Series operations. Per-row or per-window Python callbacks exceed the worker budget."
            )
        self._prepare(frame)
        columns = KEYS + list(spec.fields) + [MEMBER_SCOPE]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:

            def run(x):
                return pool.submit(self._run_ordered, spec, x[columns], KEYS, True, name)

            full = run(self._data)
            checks = []
            for pos, cut, prefix, trailing, changed in self._cuts:
                checks.append((cut, run(prefix), run(changed), pos, prefix, trailing))
            windows = [
                run(prefix.loc[trailing.lt(spec.window)])
                if (enforce_window or spec.dependency == "finite")
                and spec.dependency != "recursive"
                and pos >= spec.window
                else None
                for _, _, _, pos, prefix, trailing in checks
            ]
            values = full.result()
            observed = values.loc[self._data[MEMBER_SCOPE].eq(True)]
            stat = coverage(observed)
            if (
                observed.value.nunique() < 2
                or stat["missing_fraction"] is None
                or stat["missing_fraction"] > max_missing
            ):
                raise ValueError("Constant output or too many missing observations")
            for (cut, short, perturbed, _, prefix, _), limited in zip(
                checks, windows, strict=True
            ):
                n = len(prefix)
                expected = values.value.iloc[:n]
                if not np.allclose(
                    short.result().value, expected, rtol=1e-9, atol=1e-12, equal_nan=True
                ):
                    raise AssertionError(
                        "Earlier outputs changed after truncation at a development cutoff"
                    )
                if not np.allclose(
                    perturbed.result().value.iloc[:n],
                    expected,
                    rtol=1e-9,
                    atol=1e-12,
                    equal_nan=True,
                ):
                    raise AssertionError(
                        "Earlier outputs changed under a future-only perturbation"
                    )
                if limited is not None:
                    try:
                        part = limited.result()
                        if not np.allclose(
                            part.loc[part.date.eq(cut), "value"],
                            values.loc[values.date.eq(cut), "value"],
                            rtol=1e-9,
                            atol=1e-12,
                            equal_nan=True,
                        ):
                            raise ValueError("Actual dependency exceeds the declared window")
                    except ValueError as error:
                        if enforce_window:
                            raise
                        stat.update(window_warning=str(error), declared_window=spec.window)
        return values, stat
