#!/usr/bin/env python3
"""Measure and verify the per-window all-vitals rule against the v8 baseline."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def totals(meta, keep):
    rows = []
    for label, value in [('positive', 1), ('negative', 0)]:
        group = meta.positive.eq(value).to_numpy()
        before = meta.loc[group]; after = meta.loc[group & keep]
        rows.append({'label': label, 'windows_before': len(before), 'windows_after': len(after),
                     'windows_removed': len(before)-len(after),
                     'windows_removed_percent': 100*(1-len(after)/len(before)) if len(before) else 0,
                     'stays_before': int(before.stay_id.nunique()), 'stays_after': int(after.stay_id.nunique()),
                     'stays_removed': int(before.stay_id.nunique()-after.stay_id.nunique()),
                     'patients_before': int(before.subject_id.nunique()), 'patients_after': int(after.subject_id.nunique())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-generated', action='store_true')
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import VITALS, file_hash, load_config, write_json
    from sepsis_rerun.minimum_data import array_history_presence
    baseline = Path('work/lead_time_datasets/sepsis_rerun_v8_reconstructed_charttime-lead-time-no-overlap')
    c = load_config('configs/minimum_vitals_v9_6h.yaml')
    output = Path('work/lead_time_datasets')/(Path(c['paths']['processed']).name+'-lead-time-no-overlap')
    summary = []; causes = []; per_head = []; combinations = []
    for split in ['train', 'validation']:
        arrays = baseline/'arrays'/split
        info = json.loads((arrays/'manifest.json').read_text())
        meta = pd.read_parquet(arrays/'meta.parquet')
        indices = np.load(arrays/'prediction_indices.npy', mmap_mode='r')
        present = array_history_presence(arrays, indices, info, VITALS)
        # Directly slice randomly selected histories as an independent check.
        x = np.load(arrays/'x.npy', mmap_mode='r'); starts = np.load(arrays/'stay_start.npy', mmap_mode='r')
        cols = [info['features'].index(v+'_measured_flag') for v in VITALS]
        for row in np.random.default_rng(20261003).choice(len(meta), min(100, len(meta)), replace=False):
            end = indices[row]; left = max(starts[end], end-info['max_encoder_length']+1)
            np.testing.assert_array_equal(present[row], (x[left:end+1][:, cols] > 0).any(axis=0))
        stage2 = baseline/'stage2_inputs'/split
        events = pd.read_parquet(stage2/'events.parquet')
        aligned = np.load(stage2/'indices.npy', mmap_mode='r')
        for stage, frame, observed, target_root in [('stage1', meta, present, arrays),
                                                     ('stage2', events, present[aligned], stage2)]:
            keep = observed.all(axis=1)
            summary.extend({'stage': stage, 'split': split, **row} for row in totals(frame, keep))
            missing = ~observed
            for label, value in [('positive', 1), ('negative', 0)]:
                group = frame.positive.eq(value).to_numpy()
                for j, vital in enumerate(VITALS):
                    failure = group & missing[:, j]
                    causes.append({'stage': stage, 'split': split, 'label': label, 'vital': vital,
                                   'windows_missing_vital': int(failure.sum()),
                                   'percent_of_class_windows': 100*failure.sum()/group.sum(),
                                   'windows_missing_only_this_vital': int((failure & (missing.sum(1)==1)).sum())})
                codes = (missing[group].astype(np.uint8) * (1 << np.arange(len(VITALS)))).sum(1)
                patterns, counts = np.unique(codes[codes != 0], return_counts=True)
                for code, count in zip(patterns, counts):
                    combinations.append({'stage': stage, 'split': split, 'label': label,
                                         'missing_vitals': ','.join(v for j,v in enumerate(VITALS) if code & (1 << j)),
                                         'windows': int(count)})
            y = np.load(target_root/'y.npy', mmap_mode='r')
            valid = np.load(target_root/'valid.npy', mmap_mode='r')
            for j, h in enumerate(info['horizons']):
                for label, value in [('positive', 1), ('negative', 0)]:
                    before = valid[:, j] & (y[:, j] == value); after = before & keep
                    per_head.append({'stage': stage, 'split': split, 'head_hours': h, 'label': label,
                                     'windows_before': int(before.sum()), 'windows_after': int(after.sum()),
                                     'stays_before': int(frame.loc[before, 'stay_id'].nunique()),
                                     'stays_after': int(frame.loc[after, 'stay_id'].nunique())})
            if args.verify_generated:
                dest = output/('arrays' if stage=='stage1' else 'stage2_inputs')/split
                after = pd.read_parquet(dest/('meta.parquet' if stage=='stage1' else 'events.parquet'))
                keys = ['subject_id', 'stay_id', 'prediction_time', 'onset_time', 'outtime', 'positive']
                pd.testing.assert_frame_equal(after[keys].reset_index(drop=True), frame.loc[keep, keys].reset_index(drop=True), check_dtype=False)
                np.testing.assert_array_equal(np.load(dest/'y.npy'), y[keep])
                np.testing.assert_array_equal(np.load(dest/'valid.npy'), valid[keep])
                if stage == 'stage1':
                    actual_info = json.loads((dest/'manifest.json').read_text())
                    assert actual_info['required_history_vitals'] == VITALS
                    actual_indices = np.load(dest/'prediction_indices.npy', mmap_mode='r')
                    assert array_history_presence(dest, actual_indices, actual_info, VITALS).all()
            print(stage, split, 'windows:', len(frame), '->', int(keep.sum()), flush=True)
    for name, rows in [('summary', summary), ('missing_by_vital', causes), ('per_head', per_head), ('missing_combinations', combinations)]:
        pd.DataFrame(rows).to_csv('report/minimum_vitals_'+name+'.csv', index=False)
    report = {'status': 'generated_data_verified' if args.verify_generated else 'baseline_impact_counted',
              'rule': 'Every required vital observed at least once within each current full 12-bin history',
              'required_history_vitals': VITALS, 'source': str(baseline), 'destination': str(output),
              'baseline_dataset_id': json.loads((baseline/'manifest.json').read_text())['dataset_id'],
              'summary': summary, 'missing_causes_overlap': True, 'test_performance_evaluated': False,
              'held_out_windows_inspected_by_this_audit': False, 'new_bigquery_queries': 0,
              'observations': 'Raw measured flags only; no imputed values or future observations qualify'}
    if args.verify_generated:
        a = pd.read_parquet(baseline/'patient_split.parquet')
        b = pd.read_parquet(output/'patient_split.parquet')
        pd.testing.assert_frame_equal(a, b)
        report['patient_split_unchanged'] = True
        report['dataset_id'] = json.loads((output/'manifest.json').read_text())['dataset_id']
        report['normalization_sha256'] = file_hash(output/'normalization.json')
        report['cohort_flow'] = json.loads((Path(c['paths']['processed'])/'cohort_flow.json').read_text())
        report['exact_retained_windows_labels_and_masks_match_baseline_filter'] = True
        from sepsis_rerun.lead_time import configure_lead_time
        from sepsis_rerun.horizons import configure_horizons
        current, _ = configure_lead_time(c)  # Verify generated checksums before publication.
        projections = {}
        for h in [1, 6]:
            projected, _ = configure_horizons(current, [h])
            p = Path(projected['paths']['processed'])
            info = json.loads((p/'arrays/train/manifest.json').read_text())
            projections[str(h)] = {'root': str(p), 'dataset_id': info['dataset_id'], 'training_rows': info['training_rows']}
        marker = json.loads((output/'lead_time_manifest.json').read_text())
        verification = {'regression_log': 'artifacts/minimum_vitals_regression.log',
                        'gpu_check': 'Not run; no GPU required for data preparation'}
        log = Path(verification['regression_log'])
        if log.exists(): verification['regression_result'] = log.read_text().strip().splitlines()[-1]
        check_path = Path('artifacts/v9check6h-lead-time-no-overlap-forecast1h_device_check.json')
        if check_path.exists():
            check = json.loads(check_path.read_text())
            assert check['dataset_id'] == projections['1']['dataset_id']
            assert all(v['forward_backward_optimizer'] == 'passed' for v in check['models'].values())
            verification['device_check'] = str(check_path)
        write_json('report/latest_training_data.json', {
            'protocol': 'lead_time_specialists', 'cohort_source': 'official_sql_reconstruction',
            'required_history_vitals': VITALS, 'minimum_observations_per_required_vital': 1,
            'overlap_bins': 0, 'lookback_hours': 6, 'data_root': str(output), 'dataset_id': report['dataset_id'],
            'config': 'configs/lead_time_no_overlap_6h.yaml', 'source_config': 'configs/minimum_vitals_v9_6h.yaml',
            'rolling_feature_root': c['paths']['processed'], 'raw_root': c['paths']['raw'],
            'decision': 'report/lead_time_data_decision.md', 'cohort_audit': 'report/reconstructed_cohort_v8.json',
            'minimum_data_audit': 'report/minimum_vitals_impact.json', 'counts': 'report/lead_time_counts_6h.csv',
            'audit': 'report/lead_time_data_6h.json', 'projections': projections,
            'stage2_inputs': str(output/'stage2_inputs'), 'stage2_latents': 'Pending selected frozen Stage 1 checkpoint',
            'training_started': False, 'test_evaluated': False, 'new_bigquery_queries': 0,
            'data_files_checksum_verified': len(marker['files']), 'verification': verification,
            'legacy_cumulative_evaluator': 'Rejects this protocol; specialist rolling evaluation remains required',
            'remote_package': 'Existing uploads do not contain the v9 minimum-data rule'})
    write_json('report/minimum_vitals_impact.json', report)
    lines = ['# Minimum vital coverage: per prediction history', '',
             'Decision: 2026-10-24. Require at least one valid observed measurement of each of heart rate, SBP, DBP, MAP, respiratory rate, SpO2 and temperature within every current six-hour (12-bin) history. Measurements may occur in different bins; remaining bins may be missing. Filled values, measurements outside the history, future measurements and other stays cannot satisfy the rule.', '',
             'Apply the same rule to both outcome classes and both stages. A failing window is removed; a stay can retain its other qualifying windows. Label definitions, raw observations, patient split assignments, head ranges and zero overlap remain unchanged.', '',
             '## Stage 1 impact', '',
             '| Split | Class | Windows before | Windows after | Removed | Stays before | Stays after |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['stage'] == 'stage1':
            lines.append(f"| {row['split']} | {row['label']} | {row['windows_before']:,} | {row['windows_after']:,} | {row['windows_removed_percent']:.2f}% | {row['stays_before']:,} | {row['stays_after']:,} |")
    lines += ['', 'These stay counts refer to at least one retained specialist window across the nine heads. A stay may remain usable for one head while losing all its windows for another. Counts must not be summed across heads.', '',
              '## Stage 2 impact', '',
              '| Split | Class | Windows before | Windows after | Removed | Stays before | Stays after |',
              '|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        if row['stage'] == 'stage2':
            lines.append(f"| {row['split']} | {row['label']} | {row['windows_before']:,} | {row['windows_after']:,} | {row['windows_removed_percent']:.2f}% | {row['stays_before']:,} | {row['stays_after']:,} |")
    lines += ['', 'Stage 2 still requires first valid lab availability and uses current snapshots with 24-hour expiry. Its positive-stay weights are recomputed over its own retained windows.', '',
              '## Which vitals exclude windows?', '',
              'Stage 1 training windows with no observation of the named vital in their history:', '',
              '| Vital | Positive windows | Negative windows |', '|---|---:|---:|']
    for v in VITALS:
        counts = {row['label']: row['windows_missing_vital'] for row in causes if row['stage']=='stage1' and row['split']=='train' and row['vital']==v}
        lines.append(f"| {v} | {counts['positive']:,} | {counts['negative']:,} |")
    lines += ['', 'A window may lack several vitals, so these counts overlap. Temperature is the largest exclusion contributor in this dataset. Exclusive causes and exact missing-variable combinations are provided in the CSV files.', '',
              '## Per-head positive training stays', '', '| Head | Before | After |', '|---|---:|---:|']
    for row in per_head:
        if row['stage']=='stage1' and row['split']=='train' and row['label']=='positive':
            lines.append(f"| {row['head_hours']} h | {row['stays_before']:,} | {row['stays_after']:,} |")
    lines += ['', '## Implementation and verification', '',
              '`features.required_history_vitals` parameterizes this rule in `configs/minimum_vitals_v9_6h.yaml`. An empty list reproduces the prior minimum-coverage behavior. `cohort.require_all_vitals` is a separate legacy stay-wide filter; the new rule operates inside each prediction history.', '',
              'The feature store is rebuilt from the same v8 raw exports and patient split. Normalization is refit using only retained training histories and eligible training lab snapshots. Positive sample weights and training class multipliers are recalculated after filtering. The fixed six-hour grid, all engineered features, and pre-onset and negative-discharge cutoffs are retained.', '',
              'The intermediate rolling cohort can include a positive stay whose only complete histories end more than 12 hours before onset. Such windows cannot supervise any current specialist head. Use the specialist counts above for actual development samples; intermediate cohort-flow totals are history-coverage counts.', '',
              'The impact audit independently checks direct slices of 100 random histories in each development split. With `--verify-generated`, it checks that every retained prediction time, outcome, head target and eligibility mask exactly matches filtering the baseline. It also verifies all required vitals in the generated histories, patient-split equality and data checksums.', '',
              'No scientific training or held-out performance evaluation is run. Passing this minimum-data rule does not establish clinical label validity or predictive performance.', '',
              '## Files and reproduction', '',
              f'Current specialist dataset: `{output}`.', '',
              '`report/minimum_vitals_summary.csv` contains class/stay counts; `report/minimum_vitals_per_head.csv` contains head-specific counts; `report/minimum_vitals_missing_by_vital.csv` and `report/minimum_vitals_missing_combinations.csv` explain exclusions. The machine-readable audit is `report/minimum_vitals_impact.json`.', '',
              '```bash',
              '.venv-train/bin/sepsis-rerun --config configs/minimum_vitals_v9_6h.yaml prepare',
              '.venv-train/bin/sepsis-rerun --config configs/minimum_vitals_v9_6h.yaml pack',
              '.venv-train/bin/python scripts/prepare_lead_time_data.py --config configs/minimum_vitals_v9_6h.yaml --lookback 6',
              '.venv-train/bin/python scripts/audit_minimum_vitals.py --verify-generated',
              '```', '',
              'Source feature arrays must accompany or be resolved when packaging linked specialist arrays. Existing GPU uploads remain historical. Frozen Stage 1 representations for Stage 2 await a new selected Stage 1 checkpoint.', '',
              'Audit status: **'+report['status']+'**.', '']
    Path('report/minimum_vitals_impact.md').write_text('\n'.join(lines))
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__': main()
