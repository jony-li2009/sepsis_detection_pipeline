"""Select existing target columns without changing histories or patient partitions."""
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
from .common import digest, file_hash, horizon_validity, targets, write_json


def configure_horizons(c, horizons, prepare=True):
    c = copy.deepcopy(c)
    source = Path(c['paths']['processed'])
    available = json.loads((source / 'arrays/train/manifest.json').read_text())['horizons']
    if not horizons or len(set(horizons)) != len(horizons) or any(h not in available for h in horizons):
        raise ValueError('Choose distinct forecast horizons already present in the source arrays')
    suffix = '-forecast' + '_'.join(str(h) for h in horizons) + 'h'
    # Keep feature aliases on project scratch, outside exported model outputs.
    output = Path('work/horizon_datasets') / (source.name + suffix)
    if prepare:
        prepare_projection(source, output, horizons)
        write_json(Path('artifacts/horizon_audits') / (output.name + '.json'),
                   json.loads((output / 'audit.json').read_text()))
    c['paths']['processed'] = str(output)
    c['features']['horizons_hours'] = list(horizons)
    c['experiment'] += suffix
    return c, suffix


def audit_split(source, split, horizons, columns):
    root = source / 'arrays' / split
    info = json.loads((root / 'manifest.json').read_text())
    meta = pd.read_parquet(root / 'meta.parquet')
    y = np.asarray(np.load(root / 'y.npy', mmap_mode='r')[:, columns])
    valid = np.asarray(np.load(root / 'valid.npy', mmap_mode='r')[:, columns])
    specialist = info.get('target_protocol') == 'lead_time_specialists'
    if specialist:
        from .lead_time import supervision
        full_y, full_valid = supervision(meta, info['lead_time_edges_hours'])
        selected = [info['lead_time_edges_hours'].index(h) for h in horizons]
        expected = full_y[:, selected]; expected_valid = full_valid[:, selected]
    else:
        expected = targets(meta, horizons)
        expected_valid = horizon_validity(meta, horizons, info['forecast_cutoff'])
    separate = info.get('positive_history_format') == 'separate_windows'
    if separate:
        for j, h in enumerate(horizons):
            expected_valid[:, j] &= meta.positive.eq(0).to_numpy() | meta.sample_horizon_hours.eq(h).to_numpy()
    if not np.array_equal(y, expected) or not np.array_equal(valid, expected_valid):
        raise ValueError('Stored targets or eligibility disagree with timestamps: ' + split)
    positive_stay = meta.positive.eq(1)
    if (meta.loc[positive_stay, 'prediction_time'] >= meta.loc[positive_stay, 'onset_time']).any():
        raise ValueError('Post-onset prediction in source data')
    indices = np.load(root / 'prediction_indices.npy', mmap_mode='r')
    starts = np.load(root / 'stay_start.npy', mmap_mode='r')
    regular = indices >= 0
    left = np.zeros(len(indices), dtype='int64')
    left[regular] = np.maximum(starts[indices[regular]], indices[regular] - info['max_encoder_length'] + 1)
    lengths = np.full(len(indices), info['max_encoder_length'], dtype='int64')
    lengths[regular] = indices[regular] - left[regular] + 1
    if (lengths < info['min_encoder_length']).any():
        raise ValueError('Insufficient encoder history')
    x = np.load(root / 'x.npy', mmap_mode='r')
    flags = [j for j, name in enumerate(info['features'][:info['vital_feature_count']]) if name.endswith('_measured_flag')]
    observed = np.any(x[:, flags] > 0, axis=1)
    cumulative = np.r_[0, np.cumsum(observed, dtype=np.int64)]
    history_observed = np.zeros(len(indices), dtype='int64')
    history_observed[regular] = cumulative[indices[regular] + 1] - cumulative[left[regular]]
    current_observed = np.zeros(len(indices), dtype=bool)
    current_observed[regular] = observed[indices[regular]]
    if separate:
        ax = np.load(root / 'anchor_x.npy', mmap_mode='r')
        aflags = np.any(ax[:, :, flags] > 0, axis=2)
        selected = -indices[~regular] - 1
        history_observed[~regular] = aflags[selected].sum(1)
        current_observed[~regular] = aflags[selected, -1]
        if not np.array_equal(~regular, meta.positive.eq(1).to_numpy()):
            raise ValueError('Anchored storage must be used only for positive stays')
        if meta.loc[~regular].duplicated(['stay_id', 'sample_horizon_hours']).any():
            raise ValueError('Multiple positive anchors for a stay/horizon')
        delta = (meta.loc[~regular, 'onset_time'] - meta.loc[~regular, 'prediction_time']).dt.total_seconds() / 3600
        if not np.array_equal(delta, meta.loc[~regular, 'sample_horizon_hours'].to_numpy()):
            raise ValueError('Positive sample is not exactly onset minus horizon')
    if (history_observed == 0).any():
        raise ValueError('Prediction history has no observed vital bins')
    pos = np.sum(y * valid, axis=0, dtype=np.float64)
    neg = valid.sum(axis=0) - pos
    if ((pos == 0) | (neg == 0)).any():
        raise ValueError('Every selected horizon needs both classes in ' + split)
    report = {'rows': len(meta), 'eligible_rows': int(valid.any(1).sum()),
              'timestamp_labels_match': True, 'timestamp_eligibility_match': True,
              'no_post_onset_predictions': True, 'minimum_history_bins': int(lengths.min()),
              'median_observed_history_bins': float(np.median(history_observed)),
              'histories_without_any_vital': int((history_observed == 0).sum()),
              'fraction_current_bin_without_any_vital': float((~current_observed).mean()),
              'per_horizon': []}
    for j, h in enumerate(horizons):
        a = valid[:, j]; p = (y[:, j] == 1) & a; n = (y[:, j] == 0) & a
        report['per_horizon'].append({'horizon_hours': h, 'positive_targets': int(pos[j]),
                                     'negative_targets': int(neg[j]), 'pos_weight': float(neg[j] / pos[j]),
                                     'positive_stays_with_target': int(meta.loc[p, 'stay_id'].nunique()),
                                     'positive_patients_with_target': int(meta.loc[p, 'subject_id'].nunique()),
                                     'positive_median_observed_history_bins': float(np.median(history_observed[p])),
                                     'negative_median_observed_history_bins': float(np.median(history_observed[n]))})
    if specialist:
        weights = np.load(root / 'sample_weights.npy', mmap_mode='r')
        for j, row in enumerate(report['per_horizon']):
            p = (y[:, j] == 1) & valid[:, j]; n = (y[:, j] == 0) & valid[:, j]
            row.update(effective_positive_weight=float(weights[p].astype('float64').sum()),
                       effective_negative_weight=float(weights[n].astype('float64').sum()),
                       pos_weight=float(weights[n].astype('float64').sum()/weights[p].astype('float64').sum()))
        report['target_protocol'] = 'lead_time_specialists'
    return y, valid, report


def prepare_projection(source, output, horizons):
    source = Path(source); output = Path(output)
    base = json.loads((source / 'manifest.json').read_text())
    if json.loads((source / 'preflight.json').read_text())['status'] != 'passed':
        raise ValueError('Source dataset preflight must pass')
    identity = {'source_dataset_id': base['dataset_id'], 'source_split_id': base['split_id'],
                'horizons': list(horizons), 'splits': ['train', 'validation'], 'version': 1}
    dataset_id = digest(identity)
    if output.exists():
        marker = json.loads((output / 'projection.json').read_text())
        if marker['identity'] != identity:
            raise ValueError('Existing horizon projection differs')
        for name, checksum in marker['files'].items():
            if file_hash(output / name) != checksum:
                raise ValueError('Projected target/manifest checksum mismatch: ' + name)
        for name, checksum in marker['source_targets'].items():
            if file_hash(source / name) != checksum:
                raise ValueError('Source targets changed: ' + name)
        for split in identity['splits']:
            names = ['x.npy', 'cat.npy', 'stay_start.npy', 'prediction_indices.npy', 'meta.parquet']
            names += [name for name in ['anchor_x.npy', 'anchor_cat.npy', 'sample_weights.npy'] if (source / 'arrays' / split / name).exists()]
            for name in names:
                if (output / 'arrays' / split / name).resolve() != (source / 'arrays' / split / name).resolve():
                    raise ValueError('History/metadata alias differs')
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '-building-', dir=output.parent))
    try:
        audit = {}; source_targets = {}
        for split in identity['splits']:
            src = source / 'arrays' / split
            info = json.loads((src / 'manifest.json').read_text())
            if info['dataset_id'] != base['dataset_id'] or info['split_id'] != base['split_id']:
                raise ValueError('Source array/data identity mismatch')
            if any(h not in info['horizons'] for h in horizons):
                raise ValueError('Horizon missing in ' + split)
            columns = [info['horizons'].index(h) for h in horizons]
            y, valid, audit[split] = audit_split(source, split, horizons, columns)
            dest = temporary / 'arrays' / split; dest.mkdir(parents=True)
            names = ['x.npy', 'cat.npy', 'stay_start.npy', 'prediction_indices.npy', 'meta.parquet']
            names += [name for name in ['anchor_x.npy', 'anchor_cat.npy', 'sample_weights.npy'] if (src / name).exists()]
            for name in names:
                # Relative links still work when the completed directory is renamed.
                (dest / name).symlink_to(os.path.relpath((src / name).resolve(), dest.resolve()))
            np.save(dest / 'y.npy', y); np.save(dest / 'valid.npy', valid)
            for name in ['y.npy', 'valid.npy', 'manifest.json']:
                source_targets[f'arrays/{split}/{name}'] = file_hash(src / name)
            info.update(dataset_id=dataset_id, array_id=digest({'source_array_id': info['array_id'], 'projection': identity}),
                        horizons=list(horizons), training_rows=int(valid.any(1).sum()),
                        valid_targets_by_horizon=valid.sum(0).tolist())
            write_json(dest / 'manifest.json', info)
        projected = copy.deepcopy(base)
        projected.update(dataset_id=dataset_id, target_projection=identity)
        projected['config']['features']['horizons_hours'] = list(horizons)
        if base.get('lead_time_sampling'):
            for split in identity['splits']:
                src = source / 'stage2_inputs' / split
                dest = temporary / 'stage2_inputs' / split; dest.mkdir(parents=True)
                columns = [base['lead_time_sampling']['edges_hours'].index(h) for h in horizons]
                for name in ['indices.npy', 'labs.npy', 'sample_weights.npy', 'events.parquet']:
                    (dest / name).symlink_to(os.path.relpath((src / name).resolve(), dest.resolve()))
                for name in ['y.npy', 'valid.npy']:
                    np.save(dest / name, np.load(src / name, mmap_mode='r')[:, columns])
                    source_targets[f'stage2_inputs/{split}/{name}'] = file_hash(src / name)
                stage2_info = json.loads((src / 'manifest.json').read_text())
                stage2_info.update(dataset_id=dataset_id, horizons=list(horizons))
                write_json(dest / 'manifest.json', stage2_info)
        write_json(temporary / 'manifest.json', projected)
        (temporary / 'normalization.json').symlink_to(os.path.relpath((source / 'normalization.json').resolve(), temporary.resolve()))
        write_json(temporary / 'audit.json', {'scope': 'Train/validation target projection and history audit; no test reads',
                                            'test_accessed': False, 'source_dataset_id': base['dataset_id'], 'splits': audit})
        write_json(temporary / 'preflight.json', {'status': 'passed', 'source_preflight_inherited': True,
                                                'target_timestamp_and_history_audit': 'passed', 'test_accessed': False})
        files = {str(p.relative_to(temporary)): file_hash(p) for p in temporary.rglob('*') if p.is_file() and not p.is_symlink()}
        write_json(temporary / 'projection.json', {'identity': identity, 'files': files, 'source_targets': source_targets})
        temporary.rename(output)
    finally:
        if temporary.exists(): shutil.rmtree(temporary)
    return output
