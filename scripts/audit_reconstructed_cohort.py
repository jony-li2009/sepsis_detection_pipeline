#!/usr/bin/env python3
"""Audit the v8 cohort transition and publish the current training-data pointer."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import file_hash, load_config, write_json
    from sepsis_rerun.lead_time import configure_lead_time
    from sepsis_rerun.horizons import configure_horizons
    c = load_config('configs/reconstructed_v8_6h.yaml')
    raw = Path(c['paths']['raw']); source = Path(c['paths']['processed'])
    prior_root = Path('data/raw/sepsis_rerun_v7_known_onset_charttime')
    cohort = pd.read_parquet(raw/'cohort.parquet')
    old = pd.read_parquet(prior_root/'cohort.parquet')
    prior_split = pd.read_parquet(prior_root/'patient_split.parquet').set_index('subject_id')
    split = pd.read_parquet(raw/'patient_split.parquet').set_index('subject_id')
    assert set(prior_split.index) <= set(split.index)
    assert split.loc[prior_split.index, 'split'].equals(prior_split.split)
    assert split.index.is_unique
    comparison = pd.read_parquet(raw/'definition_membership_comparison.parquet').set_index('stay_id')
    labels = cohort.set_index('stay_id').loc[comparison.index]
    shared = comparison.table_positive.eq(1)
    assert labels.loc[shared, 'positive'].eq(1).all()
    assert labels.loc[shared, 'onset_time'].equals(comparison.loc[shared, 'table_onset_time'])
    restored_ids = comparison.index[comparison.reconstructed_positive.eq(1) & ~shared]
    assert labels.loc[restored_ids, 'positive'].eq(1).all()
    assert set(labels.index[labels.positive.eq(0)]) == set(old.loc[old.positive.eq(0), 'stay_id'])
    prepared = pd.read_parquet(source/'cohort.parquet')
    eligible = prepared[prepared.training_eligible]
    joined = eligible[['subject_id', 'split']].drop_duplicates()
    assert joined.subject_id.is_unique
    assert joined.split.eq(joined.subject_id.map(split.split)).all()
    assert json.loads((source/'normalization.json').read_text())['fit_split'] == 'train'
    assert json.loads((source/'preflight.json').read_text())['status'] == 'passed'
    current, _ = configure_lead_time(c)  # Also rechecks all generated-file checksums.
    root = Path(current['paths']['processed'])
    marker = json.loads((root/'lead_time_manifest.json').read_text())
    audit = json.loads((root/'audit.json').read_text())
    actual = {}; development_stays = set()
    for name in ['train', 'validation']:
        meta = pd.read_parquet(root/'arrays'/name/'meta.parquet')
        assert meta.subject_id.map(split.split).eq(name).all()
        assert not meta.subject_id.isin(split.index[split.split.eq('test')]).any()
        pos = meta.positive.eq(1)
        assert meta.loc[pos, 'prediction_time'].lt(meta.loc[pos, 'onset_time']).all()
        valid = np.load(root/'arrays'/name/'valid.npy', mmap_mode='r')
        y = np.load(root/'arrays'/name/'y.npy', mmap_mode='r')
        assert not ((valid & (y == 0))[pos.to_numpy()]).any()
        development_stays.update(meta.stay_id)
        actual[name] = {'windows': len(meta), 'patients': int(meta.subject_id.nunique()),
                        'positive_stays': int(meta.loc[pos, 'stay_id'].nunique()),
                        'negative_stays': int(meta.loc[~pos, 'stay_id'].nunique()),
                        'restored_positive_stays': int(meta.loc[meta.stay_id.isin(restored_ids), 'stay_id'].nunique())}
    temporal = []
    for group, f in cohort.groupby('anchor_year_group'):
        kept = eligible[eligible.anchor_year_group.eq(group)]
        temporal.append({'anchor_year_group': group,
                         'precomputed_positive_stays': int(comparison.loc[f.stay_id, 'table_positive'].eq(1).sum()),
                         'reconstructed_positive_stays': int(f.positive.eq(1).sum()),
                         'reconstructed_negative_stays': int(f.positive.eq(0).sum()),
                         'history_eligible_positive_stays': int(kept.positive.eq(1).sum()),
                         'history_eligible_negative_stays': int(kept.positive.eq(0).sum())})
    pd.DataFrame(temporal).to_csv('report/reconstructed_temporal_coverage_v8.csv', index=False)
    projections = {}
    for horizon in [1, 6]:
        projected, _ = configure_horizons(current, [horizon])
        p = Path(projected['paths']['processed'])
        info = json.loads((p/'arrays/train/manifest.json').read_text())
        projections[str(horizon)] = {'root': str(p), 'dataset_id': info['dataset_id'],
                                     'training_rows': info['training_rows']}
    flow = json.loads((source/'cohort_flow.json').read_text())
    verification = {'regression_log': 'artifacts/reconstructed_v8_final_tests.log',
                    'device_check_log': 'artifacts/reconstructed_v8_device_check.log',
                    'gpu_check': 'Not run; local CPU verification only'}
    check_path = Path('artifacts/v8check6h-lead-time-no-overlap-forecast1h_device_check.json')
    if check_path.exists():
        check = json.loads(check_path.read_text())
        if check['dataset_id'] != projections['1']['dataset_id']:
            raise ValueError('Device verification refers to a different dataset')
        assert set(check['models']) == {'stage1', 'stage2', 'single_tft', 'lstm'}
        assert all(v['forward_backward_optimizer'] == 'passed' for v in check['models'].values())
        verification['device_check'] = str(check_path)
        verification['real_data_updates'] = 'Temporary checks discarded; no scientific checkpoint'
    test_log = Path(verification['regression_log'])
    if test_log.exists():
        verification['regression_result'] = test_log.read_text().strip().splitlines()[-1]
    report = {'status': 'passed', 'decision_date': '2026-10-24', 'config': 'configs/reconstructed_v8_6h.yaml',
              'raw_root': str(raw), 'rolling_feature_root': str(source), 'training_root': str(root),
              'dataset_id': json.loads((root/'manifest.json').read_text())['dataset_id'],
              'labels_before_filtering': {'positive': int(cohort.positive.eq(1).sum()),
                                         'negative': int(cohort.positive.eq(0).sum()),
                                         'excluded_unknown': int(cohort.positive.isna().sum())},
              'cohort_flow': flow, 'split_expansion': json.loads((raw/'patient_split.json').read_text()),
              'formerly_reserved': {'total': len(restored_ids),
                                    'cohort_eligible': int(labels.loc[restored_ids, 'exclusion_reason'].eq('eligible').sum()),
                                    'history_eligible_all_splits': int(eligible.stay_id.isin(restored_ids).sum()),
                                    'specialist_development_stays': len(set(restored_ids) & development_stays)},
              'specialist_development': actual, 'temporal_coverage': temporal,
              'source_manifest_sha256': file_hash(raw/'manifest.json'),
              'normalization_sha256': file_hash(source/'normalization.json'),
              'checks': ['existing_patient_assignments_preserved', 'patient_disjoint_splits',
                         'all_precomputed_positives_and_onsets_preserved', 'negative_membership_unchanged',
                         'restored_stays_positive_only', 'no_post_onset_windows',
                         'no_positive_stay_negative_supervision', 'training_only_normalization',
                         'specialist_file_checksums_verified', 'lab_asof_and_24h_expiry'],
              'new_bigquery_queries': 0, 'training_started': False, 'test_evaluated': False,
              'stage2_latents': 'Pending selected frozen Stage 1 checkpoint', 'verification': verification}
    write_json('report/reconstructed_cohort_v8.json', report)
    write_json('report/latest_training_data.json', {
        'protocol': 'lead_time_specialists', 'cohort_source': 'official_sql_reconstruction',
        'overlap_bins': 0, 'lookback_hours': 6, 'data_root': str(root), 'dataset_id': report['dataset_id'],
        'config': 'configs/lead_time_no_overlap_6h.yaml', 'source_config': 'configs/reconstructed_v8_6h.yaml',
        'rolling_feature_root': str(source), 'decision': 'report/lead_time_data_decision.md',
        'cohort_audit': 'report/reconstructed_cohort_v8.json', 'counts': 'report/lead_time_counts_6h.csv',
        'audit': 'report/lead_time_data_6h.json', 'projections': projections,
        'stage2_inputs': str(root/'stage2_inputs'), 'stage2_latents': report['stage2_latents'],
        'training_started': False, 'test_evaluated': False, 'new_bigquery_queries': 0,
        'data_files_checksum_verified': len(marker['files']),
        'owned_data_bytes': sum((root/p).stat().st_size for p in marker['files']),
        'verification': verification,
        'legacy_cumulative_evaluator': 'Rejects this protocol; specialist rolling evaluation remains required',
        'remote_package': 'Historical uploaded packages do not contain v8; a new package is required'})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__': main()
