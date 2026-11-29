from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from sepsis_rerun.anchors import positive_anchors, bin_anchor_events, event_bounds
from sepsis_rerun.common import STATIC_CATS


def cohort():
    start = pd.Timestamp('2020-01-01 00:00')
    return pd.DataFrame([dict(subject_id=i, stay_id=i, split=split, positive=positive,
                              intime=start, outtime=start + pd.Timedelta(hours=48),
                              onset_time=start + pd.Timedelta(hours=onset, minutes=7), age=60,
                              **dict(zip(STATIC_CATS, ['M', 'MICU', 'EMERGENCY'])))
                         for i, split, positive, onset in [(1, 'train', 1, 8), (2, 'validation', 1, 20),
                                                           (3, 'train', 0, 20), (4, 'test', 1, 20)]])


def test_one_exact_anchor_per_stay_horizon_and_duration_exclusion():
    f = positive_anchors(cohort(), [1, 6, 12], 6)
    assert set(f.stay_id) == {1, 2}
    assert f.groupby('horizon_hours').size().to_dict() == {1: 2, 6: 1, 12: 1}
    assert not f.duplicated(['stay_id', 'horizon_hours']).any()
    assert ((f.onset_time - f.prediction_time).dt.total_seconds() == f.horizon_hours * 3600).all()
    assert (f.history_start >= f.intime).all()
    b = event_bounds(f)
    assert not b.stay_id.eq(4).any()
    for h in [[], [1, 1], [-1]]:
        with pytest.raises(ValueError): positive_anchors(cohort(), h, 6)


def events(anchor):
    t = anchor.prediction_time
    return pd.DataFrame({'charttime': [t - pd.Timedelta(minutes=40), t - pd.Timedelta(minutes=10),
                                       t - pd.Timedelta(minutes=5), t, t + pd.Timedelta(seconds=1)],
                         'value': [80., 100., 120., 60., 200.],
                         'variable': ['heart_rate'] * 5, 'source_type': [1] * 5}).assign(
                             available_time=lambda x: x.charttime)


def test_exact_shifted_bin_edges_exclude_future_and_engineer_counts_masks_delta():
    a = next(positive_anchors(cohort(), [1], 6).itertuples(index=False))
    grid = bin_anchor_events(events(a), a, 6)
    assert len(grid) == 12
    assert grid.prediction_time.iloc[-1] == a.prediction_time
    assert grid.outtime.eq(a.outtime).all()
    assert grid.prediction_time.iloc[-1].minute == 7
    last = grid.iloc[-1]
    assert last.heart_rate_count_val == 3
    assert last.heart_rate_last_val == 60
    assert last.heart_rate_mean_val == pytest.approx(280 / 3)
    assert last.heart_rate_std_val == pytest.approx(np.std([100, 120, 60], ddof=1))
    assert last.heart_rate_delta_last == -20
    assert last.heart_rate_measured_flag == 1
    assert last.sbp_measured_flag == 0
    assert grid.elapsed_hours.iloc[-1] == pytest.approx(7 + 7 / 60)


def test_missing_history_and_source_priority_are_explicit():
    a = next(positive_anchors(cohort(), [1], 6).itertuples(index=False))
    f = events(a).iloc[:0]
    grid = bin_anchor_events(f, a, 6)
    assert len(grid) == 12
    assert grid.heart_rate_count_val.eq(0).all()
    f = pd.DataFrame({'charttime': [a.prediction_time] * 2, 'available_time': [a.prediction_time] * 2,
                      'value': [120., 180.], 'variable': ['sbp'] * 2, 'source_type': [1, 2]})
    grid = bin_anchor_events(f, a, 6)
    assert grid.sbp_last_val.iloc[-1] == 120
    assert grid.sbp_count_val.iloc[-1] == 1
    assert grid.sbp_source_type.iloc[-1] == 1
