"""Date-level factor task for choosing between two fixed experts."""

from dataclasses import dataclass
import ast
import json

import numpy as np
import pandas as pd

from .factor import Factor
from .state import digest

TASK = 'head_pool_routing'
FAMILIES = {
    'payoff_location': ('opening_spread', 'post_entry_spread'),
    'input_stability': ('outside_reference_fraction', 'normalized_location_shift'),
}
SYSTEM = (
    'Design a causal daily state formula for choosing between two fixed expert models. '
    'Each date is one observation. The objective is future relative net performance of expert B minus A. '
    'Return a single JSON object. Use only numerical pandas or numpy, immutable inputs, and lower-case identifiers. '
    'Inputs are in a DataFrame with a unique chronological date index. Return one float Series with the same index. '
    'All windows and lags are nonnegative integer literals, trailing and no longer than 120 sessions. '
    'Use at most two declared inputs. Do not use dates as values or learn global parameters. '
    'Do not backfill, use forward data, use external sources, or imitate an adjacent-window variant of another formula.'
)


def prompt(family, feedback=None, repair=None):
    return json.dumps({
        'task': TASK, 'family': family, 'fields': FAMILIES[family],
        'deliverable': 'Return just the four output keys. Use integer JSON for window and literal rolling bounds.',
        'output_keys': ['code', 'fields', 'window', 'mechanism'],
        'feedback': feedback or [], 'repair': repair,
    }, ensure_ascii=False, sort_keys=True)


def definition(payload, family, *, allowed=None):
    fields = FAMILIES.get(family) if allowed is None else tuple(allowed)
    if not fields or not isinstance(payload, dict):
        raise ValueError('Unknown mechanism family or invalid definition')
    if payload.get('task') == TASK and payload.get('family') == family and isinstance(payload.get('schema'), dict):
        payload = payload['schema']
    if set(payload) != {'code', 'fields', 'window', 'mechanism'}:
        raise ValueError('Expected code, fields, window and mechanism')
    if not isinstance(payload['fields'], list) or not all(isinstance(x, str) for x in payload['fields']):
        raise ValueError('Fields must be a list of declared names')
    if not 1 <= len(set(payload['fields'])) == len(payload['fields']) <= 2:
        raise ValueError('Expected one or two distinct fields')
    window = payload['window']
    if isinstance(window, str) and len(window) <= 3 and window.isascii() and window.isdecimal():
        window = int(window)
    if type(window) is not int or not 1 <= window <= 120:
        raise ValueError('Expected a trailing window between 1 and 120 dates')
    factor = Factor.from_dict(payload | {'window': window, 'kind': 'TIMING_DAY', 'clock': 'close'})
    tree, _ = factor.validate(fields)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    writes = [n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    constants = {statement.targets[0].id: statement.value for statement in fn.body
                 if isinstance(statement, ast.Assign) and len(statement.targets) == 1
                 and isinstance(statement.targets[0], ast.Name) and isinstance(statement.value, ast.Constant)
                 and writes.count(statement.targets[0].id) == 1}
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
        if call.func.attr in {'ewm', 'resample', 'cummax', 'cummin', 'cumsum', 'cumprod', 'groupby', 'sort_values',
                              'sort_index', 'iloc', 'take', 'reindex', 'first', 'last', 'iat', 'loc'}:
            raise ValueError('Operator is outside the bounded daily task')
        if call.func.attr == 'rolling':
            length = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == 'window'), None)
            if isinstance(length, ast.Name):
                length = constants.get(length.id)
            if not isinstance(length, ast.Constant) or type(length.value) is not int or not 1 <= length.value <= factor.window:
                raise ValueError('Rolling window exceeds the declared bound')
    return factor


def mask_missing(spec, frame, result):
    observed = frame[list(spec.fields)].notna().all(axis=1)
    supported = observed.rolling(spec.window, min_periods=spec.window).sum().eq(spec.window)
    usable = pd.Series(supported.to_numpy(), index=frame.date)
    return result.assign(value=result.value.where(result.date.map(usable).fillna(False)))


def verified_values(sandbox, spec, frame):
    if (not frame.date.is_unique or not frame.date.is_monotonic_increasing
            or frame.date.isna().any() or set(spec.fields) - set(frame)):
        raise ValueError('Expected one chronologically ordered row per exchange session')
    selected, stats = sandbox.validate_values(spec, frame, max_missing=.30)
    longest = spec.window
    for fraction in (.45, .75):
        cut = int(len(frame) * fraction)
        sample = frame.iloc[cut - longest + 1:cut + 16]
        if cut < longest or len(sample) < longest:
            continue
        result = sandbox.compute(spec, sample).set_index('date').value.iloc[longest - 1:]
        expected = selected.set_index('date').value.reindex(result.index)
        if not np.allclose(result, expected, equal_nan=True, rtol=1e-8, atol=1e-10):
            raise ValueError('Formula exceeds its declared warmup on a truncated prefix')
    selected = mask_missing(spec, frame, selected)
    stats['missing_fraction'] = float(selected.value.isna().mean())
    if selected.value.nunique() < 2 or stats['missing_fraction'] > .30:
        raise ValueError('Too many missing dates after the declared history is required')
    return selected, stats


def future_target(entries, horizon=20):
    """Align future entry-cohort differences to decision dates without releasing immature observations."""
    fields = {'entry_date', 'edge', 'available_at'}
    if fields - set(entries) or not entries.entry_date.is_unique or not entries.entry_date.is_monotonic_increasing:
        raise ValueError('Expected a complete ordered exchange-entry calendar')
    availability = entries.available_at
    delta, maturity, end = [], [], []
    for i in range(len(entries)):
        window = entries.iloc[i:i + horizon]
        available = availability.iloc[i:i + horizon]
        end.append(window.entry_date.iloc[-1] if len(window) == horizon else pd.NaT)
        if len(window) != horizon or window.edge.isna().any() or available.isna().any():
            delta.append(np.nan)
            maturity.append(pd.NaT)
        else:
            delta.append(float(window.edge.mean()))
            maturity.append(available.max())
    return pd.DataFrame({'date': entries.entry_date, 'target': delta, 'label_end_time': maturity, 'target_end': end})


@dataclass(frozen=True)
class Gate:
    direction: int
    threshold: float
    expected_edge: float
    low_dates: int
    high_dates: int
    label_end_time: str

    def choose_b(self, value, edge_floor=.001):
        return bool(np.isfinite(value) and value * self.direction >= self.threshold and self.expected_edge > edge_floor)


def fit_gate(frame, cutoff, min_dates=120, min_bucket=20):
    cutoff = pd.Timestamp(cutoff)
    fit = frame.loc[frame.date.ge(cutoff - pd.DateOffset(years=3)) & frame.date.lt(cutoff)
                    & frame.label_end_time.lt(cutoff) & frame.target_end.lt(cutoff), ['value', 'target', 'label_end_time']]
    fit = fit.replace([np.inf, -np.inf], np.nan).dropna()
    if len(fit) < min_dates or fit.value.nunique() < 2:
        return None
    relation = fit.value.corr(fit.target, method='spearman')
    if not np.isfinite(relation) or relation == 0:
        return None
    direction = 1 if relation > 0 else -1
    score = fit.value * direction
    quantile = float(score.quantile(.75))
    high = score.ge(quantile)
    n = int(high.sum())
    if min(n, len(fit) - n) < min_bucket:
        return None
    return Gate(direction, quantile, float(fit.target[high].mean()), len(fit) - n, n,
                fit.label_end_time.max().isoformat())


def formula_id(spec, family):
    return 'state_' + digest([TASK, family, spec.ast_hash])[:16]
