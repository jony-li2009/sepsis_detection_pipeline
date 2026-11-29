import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('stage_split_statistics', 'scripts/stage_split_statistics.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_counts_distinguish_windows_stays_and_head_weights(report):
    meta = pd.DataFrame({
        'stay_id': [1, 1, 1, 2], 'subject_id': [10, 10, 10, 20], 'positive': [1, 1, 1, 0],
        'prediction_time': pd.to_datetime(['2020-01-01 10:00', '2020-01-01 11:00',
                                          '2020-01-01 11:30', '2020-01-01 10:00']),
        'onset_time': pd.to_datetime(['2020-01-01 12:00']*3 + [None]),
        'outtime': pd.to_datetime(['2020-01-02 00:00']*3 + ['2020-01-01 11:30'])})
    summary, heads = report.summarize_windows(meta, 'stage1', 'train', [1, 2])
    assert summary[0]['windows'] == 4 and summary[0]['unique_stays'] == 2
    assert heads[0]['positive_windows'] == 2 and heads[0]['effective_positive_weight'] == 1
    assert heads[0]['negative_windows'] == 1 and heads[0]['training_pos_weight'] == 1
    assert heads[1]['positive_windows'] == 1 and heads[1]['negative_windows'] == 0
    _, validation = report.summarize_windows(meta, 'stage1', 'validation', [1, 2])
    assert all(pd.isna(r['training_pos_weight']) for r in validation)
    with pytest.raises(ValueError, match='Duplicate'):
        report.summarize_windows(pd.concat([meta, meta.iloc[:1]]), 'stage1', 'train', [1, 2])


def test_lab_activation_expiry_and_all_missing_rows(report):
    now = pd.Timestamp('2020-01-02 12:00')
    event = pd.DataFrame({'prediction_time': [now], 'first_lab_available_time': [now-pd.Timedelta(hours=25)],
                          'stage1_bin_time': [now]})
    for lab in report.LABS:
        event[lab+'_missing'] = 1
        event[lab+'_available_time'] = pd.NaT
    report.check_labs(event)  # All currently missing is allowed after activation.
    event['wbc_missing'] = 0; event['wbc_available_time'] = now-pd.Timedelta(hours=24)
    report.check_labs(event)
    event['wbc_available_time'] = now-pd.Timedelta(hours=24, seconds=1)
    with pytest.raises(ValueError, match='expired'): report.check_labs(event)
    event['wbc_missing'] = 1; event['first_lab_available_time'] = now+pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match='first lab'): report.check_labs(event)
