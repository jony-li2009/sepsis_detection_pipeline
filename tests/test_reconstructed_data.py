import numpy as np
import pandas as pd

from sepsis_rerun.reconstructed_data import extend_patient_split, filter_observations


def test_existing_patients_never_move_when_labels_change():
    previous = pd.DataFrame({'subject_id': [1, 2, 3], 'split': ['test', 'train', 'validation'],
                             'patient_positive': [0, 0, 1]})
    cohort = pd.DataFrame({'subject_id': list(range(1, 104)) + [1],
                           'positive': [int(i % 2) for i in range(1, 104)] + [1]})
    first = extend_patient_split(cohort, previous, 123)
    second = extend_patient_split(cohort.sample(frac=1, random_state=12), previous, 123)
    pd.testing.assert_frame_equal(first, second)
    assert first.subject_id.is_unique
    assert first.set_index('subject_id').loc[1, 'patient_positive'] == 1
    assert first.set_index('subject_id').loc[1, 'split'] == 'test'
    assert first.set_index('subject_id').loc[2, 'split'] == 'train'
    assert first.set_index('subject_id').loc[3, 'split'] == 'validation'
    assert set(first.split) == {'train', 'validation', 'test'}


def test_restored_full_stay_vitals_cannot_cross_onset():
    t = pd.Timestamp('2020-01-01')
    cohort = pd.DataFrame({'stay_id': [1, 2, 3, 4], 'intime': [t]*4,
                           'outtime': [t+pd.Timedelta(hours=10)]*4,
                           'onset_time': [t+pd.Timedelta(minutes=75), t+pd.Timedelta(minutes=90), pd.NaT, pd.NaT],
                           'exclusion_reason': ['eligible', 'eligible', 'eligible', 'long_stay']})
    rows = pd.DataFrame({'stay_id': np.repeat([1, 2, 3, 4], 4), 'bin_index': [1, 2, 3, 21]*4})
    rows['max_available_time'] = t+pd.to_timedelta(rows.bin_index*30, unit='min')
    rows['max_charttime'] = rows.max_available_time
    out = filter_observations(rows, cohort, 'vitals')
    assert out.groupby('stay_id').bin_index.apply(list).to_dict() == {1: [1, 2], 2: [1, 2], 3: [1, 2, 3]}
    labs = pd.DataFrame({'stay_id': [1, 4], 'onset_time': [pd.NaT, pd.NaT]})
    out = filter_observations(labs, cohort, 'lab_timing')
    assert len(out) == 1
    assert out.onset_time.iloc[0] == cohort.onset_time.iloc[0]
