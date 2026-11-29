import importlib.util
from pathlib import Path

import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location('cohort_characteristics',
                                              Path('scripts/cohort_characteristics.py'))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def fixture():
    # One patient has both positive and negative stays; one admission has two
    # ICU stays. Hospital duration is repeated per ICU stay by explicit policy.
    cohort = pd.DataFrame({
        'subject_id': [1, 1, 2], 'hadm_id': [11, 11, 22], 'stay_id': [101, 102, 201],
        'positive': [1, 0, 0], 'age': [40., 40., 70.], 'gender': ['M', 'M', 'F'],
        'icu_type': ['Medical Intensive Care Unit (MICU)', 'PACU', 'PACU'],
        'admission_type': ['EW EMER.', 'EW EMER.', 'DIRECT OBSERVATION'],
        'intime': pd.to_datetime(['2020-01-01', '2020-01-03', '2020-01-01']),
        'outtime': pd.to_datetime(['2020-01-02', '2020-01-05', '2020-01-04']),
        'onset_time': pd.to_datetime(['2020-01-01 12:00', None, None]),
        'los_hours': [24., 48., 72.],
    })
    admissions = pd.DataFrame({
        'subject_id': [1, 2], 'hadm_id': [11, 22],
        'admittime': pd.to_datetime(['2020-01-01', '2020-01-01']),
        'dischtime': pd.to_datetime(['2020-01-09', '2020-01-21']),
        'hospital_expire_flag': [0, 1],
    })
    return cohort, admissions


def test_stay_level_statistics_and_nonadditive_patient_counts():
    cohort, admissions = fixture()
    frame = report.attach_hospital(cohort, admissions)
    table, numeric = report.make_table(frame, 'test')
    t = table.set_index('Characteristic')
    assert list(t.loc['Unique patients, n', report.GROUPS]) == ['2', '1', '2']
    assert t.loc['Male, n (% of ICU stays)', 'Overall'] == '2 (66.7%)'
    assert t.loc['ICU type: Other, n (%)', 'Overall'] == '2 (66.7%)'
    assert t.loc['Admission type: Other, n (%)', 'Overall'] == '1 (33.3%)'
    assert t.loc['ICU length of stay (days), median (IQR)', 'Overall'] == '2.00 (1.50–2.50)'
    assert t.loc['Hospital length of stay (days), median (IQR)', 'Overall'] == '8.00 (8.00–14.00)'
    ages = numeric[numeric.characteristic.str.startswith('Age') & numeric.group.eq('Overall')].iloc[0]
    assert ages['mean'] == 50.
    assert ages['sd'] == pytest.approx(17.3205080757)
    assert t.iloc[-1]['Negative'] == 'Not applicable'
    assert t.iloc[-1]['Positive'] == '12.00 (12.00–12.00)'


def test_other_categories_are_explicit_and_counted_once():
    cohort, _ = fixture()
    details = report.category_details(cohort)
    for field in ['icu_type', 'admission_type']:
        rows = details[details.variable.eq(field)]
        assert rows.Overall_n.sum() == 3
        assert rows.Overall_percent.sum() == pytest.approx(100)
    assert details.set_index('source_category').loc['PACU', 'table_category'] == 'Other'
    with pytest.raises(ValueError, match='repeated windows'):
        report.make_table(pd.concat([cohort, cohort.iloc[:1]]), 'bad')


def test_unmatched_or_duplicate_hospital_records_are_rejected():
    cohort, admissions = fixture()
    with pytest.raises(ValueError, match='Unmatched'):
        report.attach_hospital(cohort, admissions.iloc[:1])
    with pytest.raises(pd.errors.MergeError):
        report.attach_hospital(cohort, pd.concat([admissions, admissions.iloc[:1]]))


def test_invalid_hospital_duration_is_missing_without_excluding_stays():
    cohort, admissions = fixture()
    admissions.loc[0, 'dischtime'] = pd.Timestamp('2019-12-31')
    frame = report.attach_hospital(cohort, admissions)
    assert len(frame) == 3 and frame.hospital_los_invalid.sum() == 2
    table, numeric = report.make_table(frame, 'test')
    los = numeric[numeric.characteristic.eq('Hospital length of stay (days), median (IQR)') &
                  numeric.group.eq('Overall')].iloc[0]
    assert los['n'] == 1 and los['missing'] == 2 and los['median'] == 20
    assert table.set_index('Characteristic').loc['ICU stays, n', 'Overall'] == '3'
