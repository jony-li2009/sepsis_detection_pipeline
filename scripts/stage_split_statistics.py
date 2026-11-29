#!/usr/bin/env python3
"""Aggregate Stage 1/2 split statistics without training or evaluating models."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cohort_characteristics import (select_members, admissions_metadata, attach_hospital,
                                    make_table, category_details, subsets, GROUPS)
from sepsis_rerun.common import LABS, file_hash, load_config, write_json
from sepsis_rerun.lead_time import supervision

SPLITS = ['train', 'validation', 'test']
KEYS = ['stay_id', 'prediction_time']


def summarize_windows(meta, stage, split, edges):
    """Count actual windows separately from head-specific supervision pairs."""
    if meta.duplicated(KEYS).any(): raise ValueError('Duplicate prediction windows')
    _, valid = supervision(meta, edges)
    if not valid.any(1).all(): raise ValueError('Out-of-band or censored window')
    summaries = []; heads = []
    for group, g in subsets(meta).items():
        counts = g.groupby('stay_id').size()
        summaries.append({'stage': stage, 'split': split, 'group': group,
                          'unique_stays': g.stay_id.nunique(), 'unique_patients': g.subject_id.nunique(),
                          'windows': len(g), 'windows_per_stay_median': counts.median(),
                          'windows_per_stay_q1': counts.quantile(.25),
                          'windows_per_stay_q3': counts.quantile(.75),
                          'windows_per_stay_min': counts.min(), 'windows_per_stay_max': counts.max()})
    for j, h in enumerate(edges):
        eligible = meta.loc[valid[:, j]]
        p = eligible[eligible.positive.eq(1)]; n = eligible[eligible.positive.eq(0)]
        effective_p = p.stay_id.nunique()  # Sum of inverse windows-per-positive-stay weights.
        effective_n = n.stay_id.nunique() if split == 'train' else len(n)
        heads.append({'stage': stage, 'split': split, 'head_hours': h,
                      'lower_exclusive_hours': 0 if j == 0 else edges[j-1],
                      'upper_inclusive_hours': h, 'positive_windows': len(p), 'negative_windows': len(n),
                      'positive_stays': p.stay_id.nunique(), 'negative_stays': n.stay_id.nunique(),
                      'positive_patients': p.subject_id.nunique(), 'negative_patients': n.subject_id.nunique(),
                      'unique_patients': eligible.subject_id.nunique(),
                      'raw_positive_window_percent': 100*len(p)/len(eligible) if len(eligible) else np.nan,
                      'effective_positive_weight': effective_p, 'effective_negative_weight': effective_n,
                      'negative_sampling': 'per_stay_head' if split == 'train' else 'all_windows',
                      'sampled_negative_targets_per_epoch': effective_n if split == 'train' else np.nan,
                      'effective_positive_percent': 100*effective_p/(effective_p+effective_n) if effective_p+effective_n else np.nan,
                      'training_pos_weight': effective_n/effective_p if split == 'train' and effective_p else np.nan})
    return summaries, heads


def check_labs(events):
    if events.first_lab_available_time.isna().any() or (events.first_lab_available_time > events.prediction_time).any():
        raise ValueError('Stage 2 precedes first lab availability')
    if not events.stage1_bin_time.eq(events.prediction_time).all():
        raise ValueError('Stage 2 does not use the current history')
    for lab in LABS:
        present = events[lab+'_missing'].eq(0); at = events[lab+'_available_time']
        if not events[lab+'_missing'].isin([0, 1]).all(): raise ValueError('Invalid lab missing flag')
        if (present & (at.isna() | (at > events.prediction_time) |
                       (events.prediction_time-at > pd.Timedelta(hours=24)))).any():
            raise ValueError('Future or expired '+lab)


def align_stage2(source, split, stage1):
    cols = ['subject_id', 'stay_id', 'prediction_time', 'onset_time', 'outtime', 'positive',
            'first_lab_available_time', 'stage1_bin_time']
    cols += [lab+suffix for lab in LABS for suffix in ['_missing', '_available_time']]
    parts = [pq.read_table(p, columns=cols, filters=[('split', '=', split)]).to_pandas()
             for p in sorted((source/'stage2_grid').glob('*.parquet'))]
    raw = pd.concat(parts, ignore_index=True)
    events = raw.merge(stage1[KEYS+['subject_id', 'positive']], on=KEYS, how='inner',
                       validate='one_to_one', suffixes=('', '_stage1'))
    for col in ['subject_id', 'positive']:
        if not events[col].eq(events[col+'_stage1']).all(): raise ValueError('Stage 1/2 identity mismatch')
    events = events.drop(columns=['subject_id_stage1', 'positive_stage1'])
    events = events.sort_values(KEYS).reset_index(drop=True)
    check_labs(events)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pointer', default='report/latest_training_data.json')
    parser.add_argument('--output-dir', default='report/stage_split_statistics_v9')
    parser.add_argument('--hospital-cache', default='data/metadata/cohort_characteristics_v9')
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    pointer = json.loads(Path(args.pointer).read_text()); c = load_config(pointer['source_config'])
    source = Path(pointer['rolling_feature_root']); prepared = Path(pointer['data_root'])
    edges = c['features']['horizons_hours']
    cohort, _, _, hashes = select_members(pointer)
    hospitals, hospital_receipt = admissions_metadata(c, cohort, Path(args.hospital_cache), False)
    cohort = attach_hospital(cohort, hospitals)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((prepared/'lead_time_manifest.json').read_text())
    for path in sorted((source/'stage2_grid').glob('*.parquet')):
        sha = file_hash(path)
        if sha != manifest['source_files'][str(path.relative_to(source))]:
            raise ValueError('Stage 2 snapshot changed')
        hashes[str(path)] = sha
    summaries = []; head_rows = []; lab_rows = []; numeric_tables = []; category_tables = []
    combined = {'stage1': [], 'stage2': []}; memberships = {'stage1': {}, 'stage2': {}}
    overlap = []
    audit = json.loads((prepared/'audit.json').read_text())
    for split in SPLITS:
        meta = pd.read_parquet(source/'arrays'/split/'meta.parquet')
        _, valid = supervision(meta, edges)
        meta = meta.loc[valid.any(1)].reset_index(drop=True)
        events = align_stage2(source, split, meta)
        if split != 'test':
            path = prepared/'stage2_inputs'/split/'events.parquet'
            expected = pd.read_parquet(path, columns=KEYS).sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(events[KEYS], expected, check_dtype=False)
            hashes[str(path)] = file_hash(path)
        for stage, frame in [('stage1', meta), ('stage2', events)]:
            summary, head = summarize_windows(frame, stage, split, edges)
            summaries.extend(summary); head_rows.extend(head)
            selected = cohort[cohort.stay_id.isin(frame.stay_id.unique())].copy()
            if selected.split.ne(split).any(): raise ValueError('Incorrect split')
            if len(selected) != frame.stay_id.nunique(): raise ValueError('Missing stay demographics')
            memberships[stage][split] = set(selected.subject_id)
            table, numeric = make_table(selected, f'{stage}_{split}')
            numeric.insert(0, 'stage', stage); numeric.insert(1, 'split', split)
            numeric_tables.append(numeric)
            details = category_details(selected); details.insert(0, 'stage', stage); details.insert(1, 'split', split)
            category_tables.append(details)
            table.to_csv(out/f'{stage}_{split}_characteristics.csv', index=False)
            wide = table.rename(columns={name: f'{split.capitalize()} — {name}' for name in GROUPS})
            combined[stage].append(wide)
            p = set(selected.loc[selected.positive.eq(1), 'subject_id'])
            n = set(selected.loc[selected.positive.eq(0), 'subject_id'])
            overlap.append({'stage': stage, 'split': split, 'patients_with_both_outcomes': len(p & n)})
            if split != 'test':
                prior = audit[stage][split]
                if len(frame) != prior['rows']: raise ValueError('Prepared stage row count differs')
                for new, old in zip(head, prior['per_head']):
                    for key in ['positive_windows', 'negative_windows', 'positive_stays', 'negative_stays']:
                        if new[key] != old[key]: raise ValueError('Prepared head count differs: '+key)
            print(stage, split, len(selected), 'stays;', len(frame), 'windows', flush=True)
        for group, g in subsets(events).items():
            for lab in LABS+['all_labs_missing_or_expired']:
                flag = (g[[x+'_missing' for x in LABS]].eq(1).all(1) if lab == 'all_labs_missing_or_expired'
                        else g[lab+'_missing'].eq(0))
                lab_rows.append({'split': split, 'group': group, 'lab': lab,
                                 'measure': 'all_missing' if lab == 'all_labs_missing_or_expired' else 'currently_available',
                                 'windows': int(flag.sum()), 'denominator_windows': len(g),
                                 'percent': 100*flag.mean()})
    for stage in combined:
        for i, split in enumerate(SPLITS):
            for other in SPLITS[i+1:]:
                if memberships[stage][split] & memberships[stage][other]: raise ValueError('Patient leakage across splits')
        wide = combined[stage][0]
        for table in combined[stage][1:]: wide = wide.merge(table, on='Characteristic', validate='one_to_one')
        wide.to_csv(out/f'{stage}_characteristics_by_split.csv', index=False)
    summary = pd.DataFrame(summaries); heads = pd.DataFrame(head_rows)
    summary.to_csv(out/'sample_counts.csv', index=False)
    heads.to_csv(out/'head_counts_and_weights.csv', index=False)
    pd.DataFrame(lab_rows).to_csv(out/'stage2_lab_availability.csv', index=False)
    pd.DataFrame(overlap).to_csv(out/'patient_outcome_overlap.csv', index=False)
    pd.concat(numeric_tables, ignore_index=True).to_csv(out/'characteristics_numeric.csv', index=False)
    pd.concat(category_tables, ignore_index=True).to_csv(out/'category_breakdown.csv', index=False)
    # A compact manuscript-ready split table with one count per actual window.
    compact = []
    for stage in ['stage1', 'stage2']:
        for metric, label in [('unique_stays', 'ICU stays'), ('unique_patients', 'Unique patients'), ('windows', 'Available prediction windows')]:
            for group in GROUPS:
                row = {'Stage': stage, 'Characteristic': f'{label} — {group}'}
                for split in SPLITS:
                    n = summary.loc[summary.stage.eq(stage) & summary.split.eq(split) & summary.group.eq(group), metric].item()
                    row[split.capitalize()] = int(n)
                compact.append(row)
    pd.DataFrame(compact).to_csv(out/'split_counts_table.csv', index=False)
    notes = '''# Statistics by model stage and data split

Scope: current v9 cohort, six-hour histories, all seven vitals observed at least once per history, nine non-overlapping lead-time heads. Each stage/split includes the union of stays with at least one eligible window for any head. These tables are not restricted to the one-hour pilot. Stage 2 is a subset of Stage 1 with the same patient partition assignments.

Files:
- `stage1_characteristics_by_split.csv` and `stage2_characteristics_by_split.csv`: characteristics with Training/Validation/Test columns, each subdivided into Overall/Positive/Negative.
- Six `stage{1,2}_{train,validation,test}_characteristics.csv` files: the same statistics in separate tables.
- `split_counts_table.csv`: compact patient, stay and actual prediction-window counts.
- `sample_counts.csv`: numeric counts and windows-per-stay distributions.
- `head_counts_and_weights.csv`: positive/negative stay, patient and window counts for each head and split, raw prevalence, effective sample weights and training-only BCE positive multipliers.
- `stage2_lab_availability.csv`: current lab availability and all-labs-missing/expired counts, per Stage 2 window.
- `characteristics_numeric.csv`, `category_breakdown.csv`, and `patient_outcome_overlap.csv`: unrounded estimates, denominators, complete category mappings and within-split patient overlap between outcomes.

The split tables report available candidate windows, not inputs consumed per training epoch. Training now samples one eligible negative window per stay per head independently each epoch, using selected-head masks. If the same input is selected for several heads, its selected masks are combined. Positive windows remain unchanged, with total positive weight one per stay/head. Validation/test eligibility statistics still cover all windows. Consequently effective negative training weight is the number of eligible negative stays for that head; validation/test negative weight remains the number of eligible windows. The BCE multiplier uses training effective negative/positive weights only. Raw prevalence is not effective weighted prevalence. See ../negative_sampling_counts.csv and ../negative_sampling_epoch_examples.csv for actual per-epoch targets and example distinct-input counts.

Stage 1 counts each candidate window once in its summary. A negative window can be eligible for multiple heads, so per-head counts must not be summed to recover distinct windows. Positive windows supervise one head only.

Stage 2 starts when the first valid lab result becomes available. It includes subsequent eligible grid times, using the current six-hour vital history. Each lab value expires after 24 hours. Rows remain eligible after activation even when every current lab is missing or expired. The six labs are WBC, platelets, hemoglobin, total bilirubin, lactate and creatinine. The report verifies current-history alignment, lab availability times and expiry. It does not generate Stage 1 latents or train Stage 2.

Demographic and outcome statistics count each ICU stay once, not once per prediction window. All percentages use the column's number of ICU stays unless explicitly named otherwise. Age uses sample SD (ddof=1); IQR displays the 25th and 75th percentiles. Hospital duration and hospital mortality are attached to each included ICU stay, so multiple stays may share the same admission. The full ICU/hospital stay duration is descriptive, not truncated at onset and not supplied as a future predictor. Invalid negative hospital durations are excluded only from the hospital-LOS statistic and explicitly counted as unavailable; all other applicable counts retain those stays. Onset timing is reported only for positive stays.

Patients can have both positive and negative stays within one split; outcome-specific unique patient counts therefore need not sum to the overall count. No patient appears in multiple splits. ICU type is the first care unit. Named ICU and admission categories match the manuscript; Other names for each stage/split are in category_breakdown.csv. Negative means not meeting the operational Sepsis-3 definition, not clinically confirmed absence of sepsis.

Train/validation Stage 2 window membership is compared exactly with the existing prepared event files, and counts are checked against the saved stage/head audits. Test statistics apply the same eligibility rules to saved test metadata and lab snapshots for descriptive reporting only. They are not model performance results or a specification of continuous rolling event evaluation. No test model predictions, threshold selection, model fitting, normalization refitting or training-dataset changes are performed. Stage 2 latent generation still requires a selected frozen Stage 1 checkpoint.

Reproduce with cached local data (no BigQuery query):
```
.venv-train/bin/python scripts/stage_split_statistics.py
```
'''
    (out/'README.md').write_text(notes)
    write_json(out/'provenance.json', {
        'dataset_id': pointer['dataset_id'], 'source_sha256': hashes, 'hospital_metadata': hospital_receipt,
        'script_sha256': file_hash(Path(__file__)), 'characteristics_helper_sha256': file_hash('scripts/cohort_characteristics.py'),
        'checks': ['patient_disjoint_splits', 'stage2_subset_of_stage1', 'stage2_current_history',
                   'lab_asof_and_expiry', 'development_membership_and_head_counts_match_prepared_data'],
        'new_bigquery_queries': 0, 'test_model_evaluation': False, 'training_data_modified': False,
        'output_sha256': {str(p): file_hash(p) for p in sorted(out.glob('*.csv'))}})
    print('Saved:', out, flush=True)


if __name__ == '__main__': main()
