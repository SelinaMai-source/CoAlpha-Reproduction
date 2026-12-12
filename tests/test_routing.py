import numpy as np
import pandas as pd
import pytest

from coalpha.routing import TASK, definition, fit_gate, future_target, mask_missing


def test_targets_wait_for_every_cohort_and_keep_missing_distinct_from_cash():
    dates = pd.bdate_range('2020-01-01', periods=25)
    entries = pd.DataFrame({'entry_date': dates, 'edge': 0., 'available_at': dates + pd.Timedelta(hours=16)})
    entries.loc[17, 'available_at'] = dates[-1] + pd.Timedelta(hours=16)
    entries.loc[20, 'edge'] = np.nan
    frame = future_target(entries)
    assert frame.loc[0, 'target'] == 0 and frame.loc[0, 'label_end_time'] == entries.loc[17, 'available_at']
    assert pd.isna(frame.loc[1, 'target'])
    assert pd.isna(frame.loc[6, 'target_end'])


def test_training_purges_open_exit_and_target_windows_at_cutoff():
    dates = pd.bdate_range('2019-01-01', periods=400)
    values = np.arange(len(dates), dtype=float)
    data = pd.DataFrame({'date': dates, 'value': values, 'target': values / 10000,
                         'target_end': dates + pd.Timedelta(days=20), 'label_end_time': dates + pd.Timedelta(days=30)})
    cutoff = pd.Timestamp('2020-01-01')
    gate = fit_gate(data, cutoff)
    assert gate is not None
    assert pd.Timestamp(gate.label_end_time) < cutoff
    future = data.label_end_time.ge(cutoff)
    data.loc[future, 'target'] = -500
    assert fit_gate(data, cutoff) == gate


def test_static_task_rejects_forward_or_oversized_window():
    candidate = {'code': "def f(df):\n    return df['opening_spread'].rolling(5).mean()\n",
                 'fields': ['opening_spread'], 'mechanism': 'test', 'window': 5}
    assert definition(candidate, 'payoff_location').clock == 'close'
    with pytest.raises(ValueError):
        definition(candidate | {'window': 3}, 'payoff_location')
    with pytest.raises(ValueError):
        definition(candidate | {'code': "def f(df):\n    return df['opening_spread'].shift(-1)\n"}, 'payoff_location')


def test_api_metadata_normalizes_the_same_formula_and_masks_missing_history():
    payload = {'code': "def f(df):\n    n = 2\n    return df['opening_spread'].rolling(n).mean()\n",
               'fields': ['opening_spread'], 'window': '2', 'mechanism': 'historical mean'}
    factor = definition({'task': TASK, 'family': 'payoff_location', 'schema': payload}, 'payoff_location')
    assert factor.window == 2 and factor.code == payload['code']
    dates = pd.bdate_range('2020-01-01', periods=5)
    frame = pd.DataFrame({'date': dates, 'opening_spread': [1., 2., np.nan, 4., 5.]})
    values = pd.DataFrame({'date': dates, 'value': 0.})
    assert mask_missing(factor, frame, values).value.notna().tolist() == [False, True, False, False, True]
