#!/usr/bin/env python3
"""Reproduce publication cohort tables from the current minimum-vital dataset.

Read-only with respect to training data. --fetch-admissions permits a bounded,
read-only BigQuery query for hospital timing and mortality metadata when uncached.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis_rerun.common import digest, file_hash, load_config, write_json
from sepsis_rerun.lead_time import supervision


# Preserve the named rows in the manuscript; do not choose different top rows
# for the two outcome groups. Everything else is explicitly listed in Other.
ICU = {
    'Medical Intensive Care Unit (MICU)': 'MICU',
    'Cardiac Vascular Intensive Care Unit (CVICU)': 'CVICU',
    'Medical/Surgical Intensive Care Unit (MICU/SICU)': 'MICU/SICU',
    'Surgical Intensive Care Unit (SICU)': 'SICU',
    'Trauma SICU (TSICU)': 'TSICU',
    'Coronary Care Unit (CCU)': 'CCU',
    'Neuro Intermediate': 'Neuro Intermediate',
    'Neuro Surgical Intensive Care Unit (Neuro SICU)': 'Neuro SICU',
    'Neuro Stepdown': 'Neuro Stepdown',
}
ADMISSION = {
    'EW EMER.': 'Emergency',
    'URGENT': 'Urgent',
    'OBSERVATION ADMIT': 'Observation Admission',
    'SURGICAL SAME DAY ADMISSION': 'Same-day Surgical Admission',
    'DIRECT EMER.': 'Direct Emergency',
    'ELECTIVE': 'Elective',
}
GROUPS = ['Overall', 'Positive', 'Negative']


def subsets(frame):
    return {'Overall': frame, 'Positive': frame[frame.positive.eq(1)],
            'Negative': frame[frame.positive.eq(0)]}


def select_members(pointer):
    """Apply existing head masks to eligible metadata, including held-out membership.

    Reading test membership for a descriptive table does not run model evaluation,
    fit normalization, generate test predictors, or change the test partition.
    """
    source = Path(pointer['rolling_feature_root'])
    c = load_config(pointer['source_config'])
    edges = c['features']['horizons_hours']
    ids = {'all_heads': set(), **{f'head_{h}h': set() for h in edges}}
    split_rows = []; source_hashes = {}
    for split in ['train', 'validation', 'test']:
        path = source/'arrays'/split/'meta.parquet'
        source_hashes[str(path)] = file_hash(path)
        meta = pd.read_parquet(path)
        if meta.duplicated(['stay_id', 'prediction_time']).any():
            raise ValueError('Duplicate source windows')
        info = json.loads((path.parent/'manifest.json').read_text())
        if info.get('required_history_vitals') != pointer['required_history_vitals']:
            raise ValueError('Source arrays lack the current minimum-data rule')
        _, valid = supervision(meta, edges)
        keep = valid.any(axis=1)
        selected = meta.loc[keep]
        ids['all_heads'].update(selected.stay_id.astype(int))
        # Independently reconcile development membership with actual generated targets.
        if split != 'test':
            actual = pd.read_parquet(Path(pointer['data_root'])/'arrays'/split/'meta.parquet',
                                     columns=['stay_id', 'prediction_time'])
            pd.testing.assert_frame_equal(selected[['stay_id', 'prediction_time']].reset_index(drop=True),
                                          actual.reset_index(drop=True), check_dtype=False)
        for j, h in enumerate(edges):
            subset = meta.loc[valid[:, j]]
            ids[f'head_{h}h'].update(subset.stay_id.astype(int))
            for group, rows in subsets(subset).items():
                split_rows.append({'split': split, 'head_hours': h, 'group': group,
                                   'stays': rows.stay_id.nunique(), 'patients': rows.subject_id.nunique(),
                                   'windows': len(rows)})
        print('Selected', split, selected.stay_id.nunique(), 'stays;', len(selected), 'windows', flush=True)
    cohort = pd.read_parquet(source/'cohort.parquet')
    if cohort.stay_id.duplicated().any(): raise ValueError('Cohort must have one row per stay')
    selected = cohort[cohort.stay_id.isin(ids['all_heads'])].copy()
    if len(selected) != len(ids['all_heads']): raise ValueError('Missing cohort metadata')
    if not selected.training_eligible.all(): raise ValueError('Ineligible history in selected cohort')
    if selected.groupby('subject_id').split.nunique().max() != 1:
        raise ValueError('Patient split overlap')
    source_hashes[str(source/'cohort.parquet')] = file_hash(source/'cohort.parquet')
    return selected, ids, pd.DataFrame(split_rows), source_hashes


def admissions_metadata(c, cohort, cache_dir, fetch):
    """Cache only the hospital records linked to selected ICU stays, with provenance."""
    from sepsis_rerun.extract import client
    from google.cloud import bigquery
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(cohort.hadm_id.astype(int).unique().tolist())
    identity = {'table': c['bigquery']['hosp']+'.admissions', 'hadm_ids_hash': digest(ids),
                'fields': ['subject_id', 'hadm_id', 'admittime', 'dischtime', 'hospital_expire_flag']}
    path = cache_dir/'hospital_admissions.parquet'; receipt = cache_dir/'hospital_admissions.json'
    if path.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old['identity'] != identity or old['sha256'] != file_hash(path):
            raise ValueError('Hospital metadata cache differs; use a new --cache-dir')
        return pd.read_parquet(path), old
    if not fetch:
        raise ValueError('Hospital metadata unavailable. Run with --fetch-admissions for the bounded read-only query.')
    sql = ('SELECT '+', '.join(identity['fields'])+' FROM `'+identity['table']+'` '
           'WHERE hadm_id IN UNNEST(@hadm_ids) ORDER BY hadm_id')
    (cache_dir/'hospital_admissions.sql').write_text(sql+'\n')
    parameters = [bigquery.ArrayQueryParameter('hadm_ids', 'INT64', ids)]
    cl = client(c)
    estimate = cl.query(sql, job_config=bigquery.QueryJobConfig(
        dry_run=True, use_query_cache=False, query_parameters=parameters), timeout=60)
    cap = 1_000_000_000
    if estimate.total_bytes_processed > cap: raise ValueError('Metadata query exceeds 1 GB cap')
    print('Hospital metadata dry-run bytes:', estimate.total_bytes_processed, flush=True)
    job = cl.query(sql, job_config=bigquery.QueryJobConfig(
        maximum_bytes_billed=cap, query_parameters=parameters), timeout=60)
    result = job.result(timeout=180).to_dataframe(create_bqstorage_client=False)
    if result.hadm_id.duplicated().any() or set(result.hadm_id) != set(ids):
        raise ValueError('Hospital records missing or duplicated')
    result.to_parquet(path, index=False)
    metadata = {'identity': identity, 'job_id': job.job_id, 'rows': len(result),
                'bytes_processed': job.total_bytes_processed, 'bytes_billed': job.total_bytes_billed,
                'sha256': file_hash(path), 'read_only': True}
    write_json(receipt, metadata)
    return result, metadata


def attach_hospital(cohort, admissions):
    joined = cohort.merge(admissions, on=['subject_id', 'hadm_id'], how='left', validate='many_to_one',
                          indicator=True)
    if not joined['_merge'].eq('both').all(): raise ValueError('Unmatched hospital admission')
    joined = joined.drop(columns='_merge')
    joined['icu_los_days'] = (joined.outtime-joined.intime).dt.total_seconds()/86400
    joined['hospital_los_days'] = (joined.dischtime-joined.admittime).dt.total_seconds()/86400
    joined['onset_after_icu_hours'] = (joined.onset_time-joined.intime).dt.total_seconds()/3600
    if (joined.icu_los_days < 0).any(): raise ValueError('Negative ICU length of stay')
    # Invalid hospital timing must not silently change the established ICU cohort.
    joined['hospital_los_invalid'] = joined.hospital_los_days.lt(0)
    joined.loc[joined.hospital_los_invalid, 'hospital_los_days'] = np.nan
    joined['hospital_los_unavailable'] = joined.hospital_los_days.isna()
    if not np.allclose(joined.icu_los_days*24, joined.los_hours):
        raise ValueError('ICU length of stay disagrees with cohort export')
    if joined.groupby('subject_id').gender.nunique().max() > 1:
        raise ValueError('Inconsistent recorded sex for a patient')
    return joined


def make_table(frame, scope):
    """Stay-based descriptive statistics, sample SD, explicit n and missing counts."""
    if frame.stay_id.duplicated().any(): raise ValueError('Do not weight by repeated windows')
    rows = []; numeric = []
    def add(label, field=None, stat='count', category=None, unit='ICU stay'):
        row = {'Characteristic': label}
        for group, g in subsets(frame).items():
            record = {'scope': scope, 'characteristic': label, 'group': group, 'statistic': stat,
                      'unit': unit, 'denominator': len(g), 'missing': 0}
            if stat == 'unique':
                n = g[field].nunique(); value = f'{n:,}'; record['n'] = n
            elif stat == 'category':
                n = int(g[field].eq(category).sum()); percent = 100*n/len(g) if len(g) else np.nan
                value = f'{n:,} ({percent:.1f}%)'; record.update(n=n, percent=percent)
                record['missing'] = int(g[field].isna().sum())
            else:
                series = g[field].dropna().astype(float)
                record.update(n=len(series), missing=len(g)-len(series))
                if stat == 'mean_sd':
                    mean, sd = series.mean(), series.std(ddof=1)
                    value = f'{mean:.2f} ± {sd:.2f}' if len(series) else 'NA'
                    record.update(mean=mean, sd=sd)
                else:
                    q1, median, q3 = series.quantile([.25, .5, .75])
                    value = f'{median:.2f} ({q1:.2f}–{q3:.2f})' if len(series) else 'NA'
                    record.update(median=median, q1=q1, q3=q3)
            row[group] = value; numeric.append(record)
        rows.append(row)
    add('ICU stays, n', 'stay_id', 'unique')
    add('Unique patients, n', 'subject_id', 'unique', unit='patient')
    add('Unique hospital admissions, n', 'hadm_id', 'unique', unit='hospital admission')
    add('Age at ICU admission (years), mean ± SD', 'age', 'mean_sd')
    add('Male, n (% of ICU stays)', 'gender', 'category', 'M')
    add('Female, n (% of ICU stays)', 'gender', 'category', 'F')
    for field, mapping, title in [('icu_type', ICU, 'ICU type'), ('admission_type', ADMISSION, 'Admission type')]:
        grouped = field+'_grouped'; frame[grouped] = frame[field].map(mapping).fillna('Other')
        for label in [*mapping.values(), 'Other']:
            add(f'{title}: {label}, n (%)', grouped, 'category', label)
    add('ICU length of stay (days), median (IQR)', 'icu_los_days', 'median_iqr')
    add('Hospital length of stay (days), median (IQR)', 'hospital_los_days', 'median_iqr')
    add('Hospital length of stay unavailable, n (%)', 'hospital_los_unavailable', 'category', True)
    add('In-hospital death, n (% of ICU stays)', 'hospital_expire_flag', 'category', 1)
    add('ICU admission to sepsis onset (hours), median (IQR)', 'onset_after_icu_hours', 'median_iqr')
    # Onset is defined only for the positive cohort: do not imply it exists for controls.
    rows[-1]['Overall'] = 'Not applicable'; rows[-1]['Negative'] = 'Not applicable'
    numeric = [r for r in numeric if not (r['characteristic'] == rows[-1]['Characteristic'] and r['group'] != 'Positive')]
    return pd.DataFrame(rows), pd.DataFrame(numeric)


def category_details(frame):
    rows = []
    for field, mapping in [('icu_type', ICU), ('admission_type', ADMISSION)]:
        for category in sorted(frame[field].dropna().unique()):
            row = {'variable': field, 'source_category': category, 'table_category': mapping.get(category, 'Other')}
            for group, g in subsets(frame).items():
                n = int(g[field].eq(category).sum())
                row[group+'_n'] = n; row[group+'_percent'] = 100*n/len(g) if len(g) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pointer', default='report/latest_training_data.json')
    p.add_argument('--output-dir', default='report/cohort_characteristics_v9')
    p.add_argument('--cache-dir', default='data/metadata/cohort_characteristics_v9')
    p.add_argument('--fetch-admissions', action='store_true')
    args = p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    pointer = json.loads(Path(args.pointer).read_text()); c = load_config(pointer['source_config'])
    cohort, ids, head_counts, hashes = select_members(pointer)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    admissions, hospital_receipt = admissions_metadata(c, cohort, cache, args.fetch_admissions)
    cohort = attach_hospital(cohort, admissions)
    cohort.to_parquet(cache/'selected_stays.parquet', index=False)
    raw_tables = []
    for scope in ['all_heads', 'head_1h', 'head_6h']:
        table, numeric = make_table(cohort[cohort.stay_id.isin(ids[scope])].copy(), scope)
        table.to_csv(out/('cohort_characteristics.csv' if scope == 'all_heads' else f'cohort_characteristics_{scope}.csv'), index=False)
        raw_tables.append(numeric)
    # Split table for the main cohort; never pool repeated prediction windows.
    for split in ['train', 'validation', 'test']:
        table, numeric = make_table(cohort[cohort.split.eq(split)].copy(), split)
        table.to_csv(out/f'cohort_characteristics_{split}.csv', index=False); raw_tables.append(numeric)
    pd.concat(raw_tables, ignore_index=True).to_csv(out/'cohort_characteristics_numeric.csv', index=False)
    details = category_details(cohort); details.to_csv(out/'category_breakdown.csv', index=False)
    head_counts.to_csv(out/'eligible_counts_by_head_and_split.csv', index=False)
    sex_rows = []
    for group, g in subsets(cohort).items():
        patients = g.drop_duplicates('subject_id')
        for sex in ['M', 'F']:
            n = int(patients.gender.eq(sex).sum())
            sex_rows.append({'group': group, 'sex': sex, 'patients': n,
                             'denominator_patients': len(patients), 'percent': n*100/len(patients)})
    pd.DataFrame(sex_rows).to_csv(out/'patient_based_sex.csv', index=False)
    pos = set(cohort.loc[cohort.positive.eq(1), 'subject_id'])
    neg = set(cohort.loc[cohort.positive.eq(0), 'subject_id'])
    other = {field: details.loc[details.variable.eq(field) & details.table_category.eq('Other'),
                                'source_category'].tolist() for field in ['icu_type', 'admission_type']}
    invalid_hospital = {group: {'stays': int(g.hospital_los_invalid.sum()),
                                'hospital_admissions': int(g.loc[g.hospital_los_invalid, 'hadm_id'].nunique()),
                                'unavailable_los_stays': int(g.hospital_los_unavailable.sum())}
                        for group, g in subsets(cohort).items()}
    footnotes = f'''# Cohort characteristics: six-hour history, v9 minimum-vital rule

`cohort_characteristics.csv` is the main publication table: the union of ICU stays with at least one eligible window for any of the nine non-overlapping specialist heads, across train, validation and held-out test partitions. Each ICU stay contributes once. It is not restricted to the one-hour pilot or to Stage 2. Separate files describe the one-hour and six-hour specialist cohorts and each data split. Head 6 uses the (5,6] hour band. Held-out membership is used only for descriptive reporting, not model fitting, selection or performance evaluation.

The primary table uses stay-level age, sex, ICU/admission categories, lengths of stay and mortality. Percentages use the number of ICU stays in that column; unique patient and hospital-admission counts are exceptions explicitly named. Age is calculated at ICU admission; SD is the sample SD (ddof=1). IQR cells show the 25th and 75th percentiles, with linear interpolation. The hospital duration covers the full associated admission; multiple eligible ICU stays from the same admission repeat that hospital duration. ICU type is the first care unit recorded for the ICU stay. Admission type is the associated hospital admission type. Lengths of stay are not truncated at sepsis onset for this descriptive table. Post-onset values are not added to model inputs.

Hospital timing quality: {invalid_hospital['Overall']['hospital_admissions']:,} linked hospital admissions have discharge before admission, affecting {invalid_hospital['Overall']['stays']:,} ICU stays ({invalid_hospital['Positive']['stays']:,} positive; {invalid_hospital['Negative']['stays']:,} negative). These stays remain in every cohort count and other applicable statistic. Their invalid hospital durations are treated as unavailable for the hospital LOS median/IQR only; no absolute value, truncation to zero or invented correction is used. The table reports unavailable counts, and the numeric CSV gives valid sample sizes.

Positive and negative labels apply to ICU stays. A patient may contribute stays to both groups: {len(pos & neg):,} patients do so. Consequently the group-specific unique patient counts need not sum to the overall unique patient count. All stays from a patient remain in the same model partition. Hospital-admission counts may also overlap between outcome columns. Controls do not meet the operational Sepsis-3 definition; these labels are not clinician-adjudicated diagnoses.

The previous draft used patient-based sex counts and stay-based other statistics. `patient_based_sex.csv` supplies that alternative explicitly; its denominators must be stated if copied into the manuscript. The main table consistently uses ICU-stay denominators for male/female rows.

Other ICU types: {('; '.join(other['icu_type'])) or 'None'}.

Other admission types: {('; '.join(other['admission_type'])) or 'None'}.

The named ICU and admission categories match the existing manuscript, even if their new frequency ranking changes. `category_breakdown.csv` contains every raw category, mapped display row, count and percentage for each outcome column. Emergency maps only EW EMER.; DIRECT EMER. remains the separate Direct Emergency row. Missing categories are not silently folded into a named category.

Added descriptive rows: unique hospital admissions, in-hospital death, and time from ICU admission to the algorithmic sepsis onset. Death is the hospital admission's hospital_expire_flag, reported per eligible ICU stay, not ICU mortality. Onset timing applies only to positive stays. These are descriptive outcomes, not predictors. The numeric CSV retains unrounded estimates, denominators and missing counts. There are no hypothesis tests or p-values.

Reproduce offline after the first metadata download:

```bash
.venv-train/bin/python scripts/cohort_characteristics.py
```

First run with uncached hospital metadata uses `--fetch-admissions`. The query selects only linked hospital admissions and has a 1 GB scan cap. Cached hospital metadata and the selected stay list are under `{cache}`; aggregate publication CSVs contain no patient identifiers. Existing training files and GPU packages are unchanged.
'''
    (out/'table_notes.md').write_text(footnotes)
    missing = {name: int(cohort[name].isna().sum()) for name in
               ['age', 'gender', 'icu_type', 'admission_type', 'icu_los_days', 'hospital_los_days', 'hospital_expire_flag']}
    if any(n for field, n in missing.items() if field != 'hospital_los_days'):
        raise ValueError('Missing essential table fields; inspect numeric output before publication: '+str(missing))
    result = {'dataset_id': pointer['dataset_id'], 'scope': 'all splits; at least one valid specialist head',
              'counts': {group: {'stays': len(g), 'patients': g.subject_id.nunique(),
                                 'hospital_admissions': g.hadm_id.nunique()} for group, g in subsets(cohort).items()},
              'patients_in_both_outcome_groups': len(pos & neg), 'missing_fields': missing,
              'invalid_hospital_timing': invalid_hospital,
              'source_sha256': hashes, 'hospital_metadata': hospital_receipt,
              'script_sha256': file_hash(Path(__file__)), 'test_performance_evaluated': False,
              'training_data_modified': False,
              'output_sha256': {str(x): file_hash(x) for x in sorted(out.glob('*.csv'))}}
    write_json(out/'provenance.json', result)
    print(json.dumps(result['counts'], indent=2), flush=True)
    print('Saved tables:', out, flush=True)


if __name__ == '__main__': main()
