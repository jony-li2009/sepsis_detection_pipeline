"""Lead-time specialists: positive bands, negative stays only, no overlap.

Reuse causal histories on the original ICU-relative rolling grid. The estimated
onset is used only to select supervision, never to shift input bins or features.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import LABS, digest, file_hash, horizon_validity, targets, write_json

PROTOCOL = 'lead_time_specialists'


def supervision(meta, edges, overlap_bins=0):
    """Out-of-band positive rows are masked, never treated as negatives."""
    edges = np.asarray(edges, dtype=float)
    if overlap_bins != 0:
        raise ValueError('The agreed experiment requires zero overlap')
    if not len(edges) or not np.isfinite(edges).all() or (np.diff(np.r_[0., edges]) <= 0).any():
        raise ValueError('Lead-time edges must be positive, finite and increasing')
    positive = meta.positive.eq(1).to_numpy()
    if not meta.positive.isin([0, 1]).all():
        raise ValueError('Stay flags must be binary')
    dt = (meta.onset_time - meta.prediction_time).dt.total_seconds().to_numpy() / 3600
    if (positive & (~np.isfinite(dt) | (dt <= 0))).any():
        raise ValueError('Positive windows must precede the first onset')
    if (positive & (meta.onset_time > meta.outtime).to_numpy()).any():
        raise ValueError('First onset must be observed within the ICU stay')
    lower = np.r_[0., edges[:-1]]
    y = (positive[:, None] & (dt[:, None] > lower) & (dt[:, None] <= edges)).astype('float32')
    remaining = (meta.outtime - meta.prediction_time).dt.total_seconds().to_numpy() / 3600
    valid = np.where(positive[:, None], y > 0, remaining[:, None] >= edges)
    if (y.sum(1) > 1).any() or (valid[positive].sum(1) > 1).any():
        raise ValueError('Positive ranges overlap')
    return y, valid


def positive_weights(meta, y, valid):
    """One effective positive contribution per stay/head; controls have weight 1."""
    weights = np.ones(len(meta), dtype='float32')
    for j in range(y.shape[1]):
        selected = (y[:, j] == 1) & valid[:, j]
        counts = meta.loc[selected].groupby('stay_id').stay_id.transform('size')
        weights[selected] = 1. / counts.to_numpy(dtype='float32')
    return weights


def audit(meta, y, valid, weights, edges):
    expected_y, expected_valid = supervision(meta, edges)
    if not np.array_equal(y, expected_y) or not np.array_equal(valid, expected_valid):
        raise ValueError('Band labels or masks disagree with timestamps')
    if not np.array_equal(weights, positive_weights(meta, y, valid)):
        raise ValueError('Positive stay weights disagree with eligible band windows')
    positive = meta.positive.eq(1).to_numpy()
    if ((valid & (y == 0))[positive]).any():
        raise ValueError('A positive stay was used as negative supervision')
    rows = []
    for j, upper in enumerate(edges):
        p = valid[:, j] & (y[:, j] == 1); n = valid[:, j] & (y[:, j] == 0)
        effective_positive = float(weights[p].astype('float64').sum())
        effective_negative = float(weights[n].astype('float64').sum())
        stays = int(meta.loc[p, 'stay_id'].nunique())
        if not np.isclose(effective_positive, stays, rtol=1e-7, atol=1e-6):
            raise ValueError('Positive contribution is not one per stay/head')
        counts = meta.loc[p].groupby('stay_id').size()
        rows.append({'head_hours': upper, 'lower_exclusive_hours': 0 if j == 0 else edges[j-1],
                     'upper_inclusive_hours': upper, 'positive_windows': int(p.sum()),
                     'positive_stays': stays, 'positive_patients': int(meta.loc[p, 'subject_id'].nunique()),
                     'negative_windows': int(n.sum()), 'negative_stays': int(meta.loc[n, 'stay_id'].nunique()),
                     'effective_positive_weight': effective_positive, 'effective_negative_weight': effective_negative,
                     'training_pos_weight': effective_negative / effective_positive if effective_positive else None,
                     'minimum_positive_windows_per_stay': int(counts.min()) if len(counts) else 0,
                     'maximum_positive_windows_per_stay': int(counts.max()) if len(counts) else 0})
    return {'rows': len(meta), 'no_positive_stay_negative_supervision': True,
            'nonoverlapping_positive_bands': True, 'timestamp_labels_and_masks_match': True,
            'positive_weight_sums_equal_stay_counts': True, 'per_head': rows}


def link(source, target):
    target.symlink_to(os.path.relpath(Path(source).resolve(), target.parent.resolve()))


def history_audit(root, meta, indices, info):
    starts = np.load(root / 'stay_start.npy', mmap_mode='r')
    left = np.maximum(starts[indices], indices - info['max_encoder_length'] + 1)
    lengths = indices - left + 1
    if (lengths < info['min_encoder_length']).any():
        raise ValueError('Prediction lacks a full encoder history')
    if not np.array_equal(indices, meta.history_row_index.to_numpy()):
        raise ValueError('History indices disagree with metadata')
    x = np.load(root / 'x.npy', mmap_mode='r')
    flags = [j for j, name in enumerate(info['features']) if name.endswith('_measured_flag')]
    observed = np.any(x[:, flags] > 0, axis=1)
    cumulative = np.r_[0, np.cumsum(observed, dtype='int64')]
    counts = cumulative[indices + 1] - cumulative[left]
    if (counts == 0).any():
        raise ValueError('Prediction history has no observed vital bin')
    required = info.get('required_history_vitals', [])
    if required:
        from .minimum_data import array_history_presence
        if not array_history_presence(root, indices, info, required).all():
            raise ValueError('Prediction history lacks a required observed vital')
    return {'minimum_history_bins': int(lengths.min()), 'no_empty_vital_histories': True,
            'required_history_vitals': required,
            'each_required_vital_observed_in_every_history': bool(required),
            'median_observed_history_bins': float(np.median(counts)),
            'history_grid': 'Unchanged ICU-relative 30-minute grid; onset never shifts inputs'}


def prepare(source, output):
    source = Path(source); output = Path(output)
    base = json.loads((source / 'manifest.json').read_text())
    if json.loads((source / 'preflight.json').read_text())['status'] != 'passed':
        raise ValueError('Source preflight must pass')
    info = json.loads((source / 'arrays/train/manifest.json').read_text())
    edges = info['horizons']
    if info.get('positive_history_format') or info['min_encoder_length'] != info['max_encoder_length']:
        raise ValueError('Source must have full rolling histories')
    if json.loads((source / 'normalization.json').read_text())['fit_split'] != 'train':
        raise ValueError('Normalization must be fit on training patients only')
    identity = {'version': 1, 'protocol': PROTOCOL, 'source_dataset_id': base['dataset_id'],
                'split_id': base['split_id'], 'edges_hours': edges, 'overlap_bins': 0,
                'positive_weighting': 'inverse windows per stay per head', 'splits': ['train', 'validation'],
                'normalization_sha256': file_hash(source / 'normalization.json')}
    source_files = {}
    for split in identity['splits']:
        for name in ['manifest.json', 'meta.parquet', 'x.npy', 'cat.npy', 'stay_start.npy',
                     'prediction_indices.npy', 'y.npy', 'valid.npy']:
            key = f'arrays/{split}/{name}'; source_files[key] = file_hash(source / key)
    parts = sorted((source / 'stage2_grid').glob('*.parquet'))
    if not parts:
        raise ValueError('Source has no grid-based Stage 2 lab snapshots')
    for part in parts:
        source_files[str(part.relative_to(source))] = file_hash(part)
    identity['source_files_id'] = digest(source_files)
    dataset_id = digest(identity)
    if output.exists():
        marker = json.loads((output / 'lead_time_manifest.json').read_text())
        if marker['identity'] != identity:
            raise ValueError('Existing lead-time dataset differs')
        for name, sha in marker['files'].items():
            if file_hash(output / name) != sha:
                raise ValueError('Lead-time dataset checksum mismatch: ' + name)
        for split in identity['splits']:
            for name in ['x.npy', 'cat.npy', 'stay_start.npy']:
                if (output / 'arrays' / split / name).resolve() != (source / 'arrays' / split / name).resolve():
                    raise ValueError('Feature alias differs')
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '-building-', dir=output.parent))
    reports = {}; stage2_reports = {}; selected_meta = {}; split_patients = {}
    try:
        for split in identity['splits']:
            src = source / 'arrays' / split
            si = json.loads((src / 'manifest.json').read_text())
            if si['dataset_id'] != base['dataset_id'] or si['split_id'] != base['split_id'] or si['horizons'] != edges:
                raise ValueError('Source array identity or horizons differ')
            meta = pd.read_parquet(src / 'meta.parquet')
            if meta.duplicated(['stay_id', 'prediction_time']).any():
                raise ValueError('Duplicate rolling prediction window')
            source_y = np.load(src / 'y.npy', mmap_mode='r')
            source_valid = np.load(src / 'valid.npy', mmap_mode='r')
            if not np.array_equal(source_y, targets(meta, edges)) or not np.array_equal(source_valid, horizon_validity(meta, edges, si['forecast_cutoff'])):
                raise ValueError('Source targets or follow-up disagree with timestamps')
            y, valid = supervision(meta, edges); keep = np.flatnonzero(valid.any(1))
            source_indices = np.load(src / 'prediction_indices.npy', mmap_mode='r')
            indices = np.asarray(source_indices[keep])
            chosen = meta.iloc[keep].copy().reset_index(drop=True)
            chosen['source_row_index'] = keep; chosen['row_index'] = np.arange(len(chosen))
            chosen['sample_horizon_hours'] = np.where(chosen.positive.eq(1), np.asarray(edges)[y[keep].argmax(1)], 0)
            chosen['lead_time_hours'] = (chosen.onset_time - chosen.prediction_time).dt.total_seconds() / 3600
            y = y[keep]; valid = valid[keep]; weights = positive_weights(chosen, y, valid)
            reports[split] = audit(chosen, y, valid, weights, edges)
            reports[split].update(history_audit(src, chosen, indices, si))
            reports[split]['excluded_positive_windows_outside_all_ranges'] = int((meta.positive.eq(1) & ~pd.Series(valid_any(meta, edges))).sum())
            if any(row['positive_windows'] == 0 or row['negative_windows'] == 0 for row in reports[split]['per_head']):
                raise ValueError('Every training/validation head requires both classes')
            dest = temporary / 'arrays' / split; dest.mkdir(parents=True)
            for name in ['x.npy', 'cat.npy', 'stay_start.npy']: link(src / name, dest / name)
            for name, array in [('y', y), ('valid', valid), ('prediction_indices', indices), ('sample_weights', weights)]:
                np.save(dest / (name + '.npy'), array)
            chosen.to_parquet(dest / 'meta.parquet', index=False)
            si.update(dataset_id=dataset_id, array_id=digest({'source': si['array_id'], 'identity': identity}),
                      rows=len(chosen), training_rows=len(chosen), valid_targets_by_horizon=valid.sum(0).tolist(),
                      target_protocol=PROTOCOL, lead_time_edges_hours=edges, overlap_bins=0,
                      positive_weighting=identity['positive_weighting'], sample_weights_format='per_row')
            write_json(dest / 'manifest.json', si)
            selected_meta[split] = chosen[['stay_id', 'prediction_time', 'row_index', 'positive', 'subject_id', 'history_row_index']]
            split_patients[split] = set(chosen.subject_id)
            print('Prepared specialists', split, len(chosen), 'windows', flush=True)
        if split_patients['train'] & split_patients['validation']:
            raise ValueError('Patient overlap across development splits')
        # Predicate-filter snapshots before constructing Stage 2 training tables.
        stage2_parts = {split: [] for split in identity['splits']}
        for part in parts:
            frame = pq.read_table(part, filters=[('split', 'in', identity['splits'])]).to_pandas()
            for split in identity['splits']:
                frame_split = frame[frame.split.eq(split)]
                aligned = frame_split.merge(selected_meta[split], on=['stay_id', 'prediction_time'],
                                            how='inner', validate='one_to_one', suffixes=('', '_stage1'))
                if not np.array_equal(aligned.positive, aligned.positive_stage1):
                    raise ValueError('Stage 1/2 stay flags differ')
                if not np.array_equal(aligned.subject_id, aligned.subject_id_stage1):
                    raise ValueError('Stage 1/2 patient identity differs')
                stage2_parts[split].append(aligned)
        from .arrays import normalize
        stats = json.loads((source / 'normalization.json').read_text())
        for split in identity['splits']:
            events = pd.concat(stage2_parts[split], ignore_index=True).sort_values(['stay_id', 'prediction_time']).reset_index(drop=True)
            if events.empty or events.duplicated(['stay_id', 'prediction_time']).any():
                raise ValueError('Empty or duplicate Stage 2 windows')
            if (events.first_lab_available_time > events.prediction_time).any() or not (events.stage1_bin_time == events.prediction_time).all():
                raise ValueError('Stage 2 must use a current latent after first lab arrival')
            for lab in LABS:
                at = events[lab + '_available_time']; present = events[lab + '_missing'].eq(0)
                if (present & (at.isna() | (at > events.prediction_time) | (events.prediction_time-at > pd.Timedelta(hours=24)))).any():
                    raise ValueError('Future or expired Stage 2 lab')
            y, valid = supervision(events, edges); weights = positive_weights(events, y, valid)
            stage2_reports[split] = audit(events, y, valid, weights, edges)
            stage2_reports[split]['rows_after_first_lab_time'] = int((events.prediction_time > events.first_lab_available_time).sum())
            stage2_reports[split]['rows_with_all_labs_expired_or_missing'] = int(events[[lab+'_missing' for lab in LABS]].eq(1).all(1).sum())
            stage2_reports[split]['lab_availability_and_expiry_audit'] = 'passed'
            dest = temporary / 'stage2_inputs' / split; dest.mkdir(parents=True)
            for name, array in [('indices', events.row_index.to_numpy(dtype='int64')), ('labs', normalize(events, LABS + [lab+'_missing' for lab in LABS], stats)),
                                ('y', y), ('valid', valid), ('sample_weights', weights)]:
                np.save(dest / (name + '.npy'), array)
            # Replace inherited cumulative labels with the actual band supervision.
            for j, h in enumerate(edges): events[f'y_{h}'] = y[:, j]; events[f'valid_{h}'] = valid[:, j]
            events = events.drop(columns=['positive_stage1', 'subject_id_stage1'])
            events.to_parquet(dest / 'events.parquet', index=False)
            write_json(dest / 'manifest.json', {'dataset_id': dataset_id, 'split_id': base['split_id'],
                       'target_protocol': PROTOCOL, 'horizons': edges, 'rows': len(events),
                       'latent_status': 'Generate from a selected frozen Stage 1 checkpoint; current window for every row',
                       'expired_labs': 'Value is missing; post-first-arrival prediction rows remain eligible'})
            print('Prepared Stage 2', split, len(events), 'post-lab windows', flush=True)
        link(source / 'normalization.json', temporary / 'normalization.json')
        for name in ['cohort.parquet', 'patient_split.parquet']:
            if (source / name).exists(): link(source / name, temporary / name)
        new_base = copy.deepcopy(base)
        new_base.update(dataset_id=dataset_id, lead_time_sampling=identity)
        new_base['config']['experiment'] = output.name
        new_base['config']['paths']['processed'] = str(output)
        new_base['config']['features'].update(target_protocol=PROTOCOL, lead_time_edges_hours=edges, overlap_bins=0,
                                             positive_weighting=identity['positive_weighting'])
        write_json(temporary / 'manifest.json', new_base)
        write_json(temporary / 'audit.json', {'source_dataset_id': base['dataset_id'], 'protocol': PROTOCOL,
                   'test_arrays_accessed': False, 'patient_disjoint_train_validation': True,
                   'stage1': reports, 'stage2': stage2_reports,
                   'normalization': 'Verified inherited training-only statistics; no refit',
                   'new_bigquery_queries': 0})
        write_json(temporary / 'preflight.json', {'status': 'passed', 'source_preflight_inherited': True,
                   'band_timestamp_history_weight_lab_audits': 'passed', 'test_evaluated': False})
        files = {str(p.relative_to(temporary)): file_hash(p) for p in temporary.rglob('*') if p.is_file() and not p.is_symlink()}
        write_json(temporary / 'lead_time_manifest.json', {'identity': identity, 'files': files, 'source_files': source_files})
        temporary.rename(output)
    finally:
        if temporary.exists(): shutil.rmtree(temporary)
    return output


def valid_any(meta, edges):
    return supervision(meta, edges)[1].any(1)


def configure_lead_time(c, prepare_data=True):
    c = copy.deepcopy(c); source = Path(c['paths']['processed'])
    suffix = '-lead-time-no-overlap'
    output = Path('work/lead_time_datasets') / (source.name + suffix)
    if prepare_data: prepare(source, output)
    source_info = json.loads((source / 'manifest.json').read_text())
    c['paths']['processed'] = str(output); c['experiment'] += suffix
    c['features'].update(target_protocol=PROTOCOL, lead_time_edges_hours=list(c['features']['horizons_hours']), overlap_bins=0,
                         positive_weighting='inverse windows per stay per head',
                         rolling_source_dataset_id=source_info['dataset_id'],
                         rolling_source_normalization_sha256=file_hash(source / 'normalization.json'))
    return c, suffix
