"""Build exact positive histories and keep all eligible negative-stay windows."""
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .anchors import positive_anchors, bin_anchor_events
from .arrays import normalize
from .common import VITALS, LABS, digest, file_hash, targets, horizon_validity, write_json


def make_positive_histories(c, export_root, output):
    """One auditable feature cache, independent of GPU and negative sampling."""
    source = Path(c['paths']['processed']); export_root = Path(export_root); output = Path(output)
    source_info = json.loads((source / 'arrays/train/manifest.json').read_text())
    raw = json.loads((export_root / 'manifest.json').read_text())
    if file_hash(export_root / 'vitals.parquet') != raw['sha256']:
        raise ValueError('Timestamped vital export checksum mismatch')
    history = source_info['max_encoder_length'] / 2
    horizons = source_info['horizons']
    anchors = positive_anchors(pd.read_parquet(source / 'cohort.parquet'), horizons, history)
    identity = {'source_dataset_id': source_info['dataset_id'], 'split_id': source_info['split_id'],
                'raw_vitals_sha256': raw['sha256'], 'horizons': horizons, 'history_hours': history,
                'normalization_sha256': file_hash(source / 'normalization.json'),
                'negative_sampling': 'all eligible rolling windows from negative stays', 'version': 1}
    if (output / 'manifest.json').exists():
        marker = json.loads((output / 'manifest.json').read_text())
        if marker['identity'] != identity or file_hash(output / 'positive_histories.parquet') != marker['sha256']:
            raise ValueError('Exact positive feature cache differs')
        return output
    output.mkdir(parents=True, exist_ok=True)
    from .prepare import iter_stays, lab_snapshots
    labs = pd.read_parquet(Path(c['paths']['raw']) / 'labs.parquet')
    labs = labs[labs.stay_id.isin(anchors.stay_id)]
    for name in ['charttime', 'storetime']: labs[name] = labs[name].astype('datetime64[ns]')
    lab_groups = {sid: f for sid, f in labs.groupby('stay_id', sort=False)}
    del labs
    groups = {int(sid): f for sid, f in anchors.groupby('stay_id', sort=False)}
    columns = list(dict.fromkeys(source_info['features'] + source_info['category_columns']))
    pending = []; count = 0; excluded = []; rows = []; written = set()
    partial = output / 'positive_histories.partial.parquet'; writer = None
    try:
        for sid, events in iter_stays(export_root / 'vitals.parquet'):
            if sid not in groups:
                raise ValueError('Export contains stay outside development anchors')
            written.add(sid)
            for a in groups[sid].itertuples(index=False):
                grid = bin_anchor_events(events, a, history)
                observed = grid[[v + '_measured_flag' for v in VITALS]].max(axis=1).gt(0).sum()
                if observed < c['features'].get('minimum_observed_history_bins', 1):
                    excluded.append({'stay_id': sid, 'split': a.split, 'horizon_hours': a.horizon_hours,
                                     'reason': 'no_observed_vital_in_exact_history'})
                    continue
                snapshot = lab_snapshots(grid.prediction_time, lab_groups.get(sid, pd.DataFrame(
                    {'storetime': pd.to_datetime([]), 'charttime': pd.to_datetime([]),
                     'labevent_id': [], 'variable': [], 'value': []})), c['features']['lab_lookback_hours'])
                for col in LABS + [v + '_missing' for v in LABS]: grid[col] = snapshot[col].to_numpy()
                grid['sample_horizon_hours'] = a.horizon_hours
                grid['sample_prediction_time'] = a.prediction_time
                grid['split'] = a.split
                grid['history_start'] = a.history_start
                selected = grid[columns + ['subject_id', 'stay_id', 'onset_time', 'outtime', 'positive',
                                           'prediction_time', 'sample_prediction_time', 'sample_horizon_hours',
                                           'history_start', 'split']].copy()
                pending.append(selected)
                rows.append({'stay_id': sid, 'subject_id': a.subject_id, 'split': a.split,
                             'horizon_hours': a.horizon_hours, 'observed_history_bins': int(observed)})
                count += 1
                if len(pending) >= 250:
                    table = pa.Table.from_pandas(pd.concat(pending, ignore_index=True), preserve_index=False)
                    if writer is None: writer = pq.ParquetWriter(partial, table.schema, compression='zstd')
                    writer.write_table(table.cast(writer.schema)); pending = []
                    print('Built exact positive histories:', count, flush=True)
        if pending:
            table = pa.Table.from_pandas(pd.concat(pending, ignore_index=True), preserve_index=False)
            if writer is None: writer = pq.ParquetWriter(partial, table.schema, compression='zstd')
            writer.write_table(table.cast(writer.schema))
    finally:
        if writer is not None: writer.close()
    if writer is None: raise ValueError('No usable positive histories')
    partial.replace(output / 'positive_histories.parquet')
    missing = anchors[~anchors.stay_id.isin(written)]
    for a in missing.itertuples(index=False):
        excluded.append({'stay_id': int(a.stay_id), 'split': a.split, 'horizon_hours': int(a.horizon_hours),
                         'reason': 'no_timestamped_vitals_in_export_bounds'})
    pd.DataFrame(rows).to_csv(output / 'positive_counts.csv', index=False)
    pd.DataFrame(excluded, columns=['stay_id', 'split', 'horizon_hours', 'reason']).to_csv(
        output / 'excluded_positive_anchors.csv', index=False)
    write_json(output / 'manifest.json', {'identity': identity, 'sha256': file_hash(output / 'positive_histories.parquet'),
                                         'samples': count, 'excluded_anchors': len(excluded), 'test_accessed': False})
    return output


def configure_anchors(c, prepare=True):
    c = copy.deepcopy(c); source = Path(c['paths']['processed'])
    history = c['features']['max_encoder_length'] / 2
    cache = Path('data/anchored_inputs') / f'lookback{history:g}h'
    scratch_cache = Path('work/anchored_inputs') / f'lookback{history:g}h'
    if (scratch_cache / 'manifest.json').exists(): cache = scratch_cache
    output = Path('work/anchored_datasets') / (source.name + '-onset-anchored')
    if prepare: prepare_anchored(source, cache, output)
    c['paths']['processed'] = str(output)
    c['features']['positive_sampling'] = 'one exact onset-minus-horizon anchor per positive stay'
    c['features']['negative_sampling'] = 'all eligible rolling windows from negative stays'
    c['features']['rolling_source_dataset_id'] = json.loads((source / 'manifest.json').read_text())['dataset_id']
    c['features']['rolling_source_normalization_sha256'] = file_hash(source / 'normalization.json')
    c['experiment'] += '-onset-anchored'
    return c, '-anchored'


def prepare_anchored(source, cache, output):
    source = Path(source); cache = Path(cache); output = Path(output)
    base = json.loads((source / 'manifest.json').read_text())
    marker = json.loads((cache / 'manifest.json').read_text())
    ident = marker['identity']
    if ident['source_dataset_id'] != base['dataset_id'] or ident['split_id'] != base['split_id']:
        raise ValueError('Exact-anchor features do not match source data and patient split')
    if file_hash(cache / 'positive_histories.parquet') != marker['sha256']:
        raise ValueError('Exact-anchor feature checksum mismatch')
    if file_hash(source / 'normalization.json') != ident['normalization_sha256']:
        raise ValueError('Source normalization changed')
    if json.loads((source / 'preflight.json').read_text())['status'] != 'passed':
        raise ValueError('Source preflight must pass')
    identity = dict(ident, positive_histories_sha256=marker['sha256'])
    dataset_id = digest(identity)
    if output.exists():
        saved = json.loads((output / 'anchor_manifest.json').read_text())
        if saved['identity'] != identity: raise ValueError('Existing anchored dataset differs')
        for name, sha in saved['files'].items():
            if file_hash(output / name) != sha: raise ValueError('Anchored dataset checksum mismatch: ' + name)
        for name, sha in saved['source_files'].items():
            if file_hash(source / name) != sha: raise ValueError('Source sample metadata changed: ' + name)
        for split in ['train', 'validation']:
            for name in ['x.npy', 'cat.npy', 'stay_start.npy']:
                if (output / 'arrays' / split / name).resolve() != (source / 'arrays' / split / name).resolve():
                    raise ValueError('Anchored history alias differs')
        return output
    positives = pd.read_parquet(cache / 'positive_histories.parquet')
    stats = json.loads((source / 'normalization.json').read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '-building-', dir=output.parent))
    source_files = {}; report = {}
    try:
        for split in ['train', 'validation']:
            src = source / 'arrays' / split; dest = temporary / 'arrays' / split; dest.mkdir(parents=True)
            info = json.loads((src / 'manifest.json').read_text()); horizons = info['horizons']
            meta = pd.read_parquet(src / 'meta.parquet')
            if meta.stay_id[meta.positive.eq(1)].isin(positives.loc[positives['split'].ne(split), 'stay_id']).any():
                raise ValueError('Positive feature cache crosses patient split')
            negative = meta.positive.eq(0).to_numpy()
            source_valid = np.load(src / 'valid.npy', mmap_mode='r')
            keep = np.flatnonzero(negative & source_valid.any(1))
            controls = meta.iloc[keep].copy(); controls['sample_horizon_hours'] = 0
            if not np.array_equal(source_valid[keep], horizon_validity(controls, horizons, info['forecast_cutoff'])):
                raise ValueError('Negative source cutoff disagrees with timestamps')
            if np.load(src / 'y.npy', mmap_mode='r')[keep].any():
                raise ValueError('Negative stay has positive source target')
            f = positives[positives['split'] == split].sort_values(['stay_id', 'sample_horizon_hours', 'prediction_time'])
            groups = list(f.groupby(['stay_id', 'sample_horizon_hours'], sort=False))
            bins = info['max_encoder_length']; n = len(groups)
            ax = np.lib.format.open_memmap(dest / 'anchor_x.npy', mode='w+', dtype='float32',
                                          shape=(n, bins, len(info['features'])))
            ac = np.lib.format.open_memmap(dest / 'anchor_cat.npy', mode='w+', dtype='int64',
                                          shape=(n, bins, len(info['category_columns'])))
            positive_meta = []
            for k, ((sid, h), g) in enumerate(groups):
                if len(g) != bins or not g.prediction_time.diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all():
                    raise ValueError('Exact positive history lacks full consecutive bins')
                last = g.iloc[-1]
                if last.prediction_time != last.onset_time - pd.Timedelta(hours=h):
                    raise ValueError('Positive endpoint differs from onset minus horizon')
                if not g.sample_prediction_time.eq(last.prediction_time).all():
                    raise ValueError('Positive cache endpoint changed within history')
                ax[k] = normalize(g, info['features'], stats)
                for j, col in enumerate(info['category_columns']):
                    values = g[col].astype('int64').astype(str) if col.endswith('_source_type') else g[col].astype(str)
                    ac[k, :, j] = values.map(stats['categories'][col]).fillna(0).to_numpy(dtype='int64')
                positive_meta.append({name: last[name] for name in ['subject_id', 'stay_id', 'prediction_time',
                                                                   'onset_time', 'outtime', 'positive', 'sample_horizon_hours']})
            ax.flush(); ac.flush(); del ax, ac
            pm = pd.DataFrame(positive_meta)
            valid_positive = np.column_stack([pm.sample_horizon_hours.eq(h).to_numpy() for h in horizons])
            pm['history_row_index'] = -np.arange(1, n + 1)
            pm['history_storage'] = 'exact_anchor'; controls['history_storage'] = 'source_negative_grid'
            combined = pd.concat([controls, pm], ignore_index=True)
            combined['row_index'] = np.arange(len(combined))
            combined.to_parquet(dest / 'meta.parquet', index=False)
            source_indices = np.load(src / 'prediction_indices.npy', mmap_mode='r')
            np.save(dest / 'prediction_indices.npy', np.r_[source_indices[keep], -np.arange(1, n + 1)])
            np.save(dest / 'y.npy', targets(combined, horizons))
            valid = np.r_[np.asarray(source_valid[keep]), valid_positive]
            np.save(dest / 'valid.npy', valid)
            for name in ['x.npy', 'cat.npy', 'stay_start.npy']:
                (dest / name).symlink_to(os.path.relpath((src / name).resolve(), dest.resolve()))
            for name in ['meta.parquet', 'prediction_indices.npy', 'y.npy', 'valid.npy', 'manifest.json']:
                source_files[f'arrays/{split}/{name}'] = file_hash(src / name)
            info.update(dataset_id=dataset_id, array_id=digest({'source_array_id': info['array_id'], 'anchors': identity}),
                        rows=len(combined), positive_history_format='separate_windows',
                        positive_sampling='one exact onset-minus-horizon anchor per positive stay',
                        negative_sampling=ident['negative_sampling'], training_rows=int(valid.any(1).sum()),
                        valid_targets_by_horizon=valid.sum(0).tolist())
            write_json(dest / 'manifest.json', info)
            from .horizons import audit_split
            # This audit uses the just-written arrays, before marking them complete.
            _, _, report[split] = audit_split(temporary, split, horizons, list(range(len(horizons))))
        projected = copy.deepcopy(base); projected.update(dataset_id=dataset_id, onset_anchor_sampling=identity)
        projected['config']['features'].update(
            positive_sampling='one exact onset-minus-horizon anchor per positive stay',
            negative_sampling=ident['negative_sampling'])
        write_json(temporary / 'manifest.json', projected)
        (temporary / 'normalization.json').symlink_to(os.path.relpath((source / 'normalization.json').resolve(), temporary.resolve()))
        write_json(temporary / 'audit.json', {'sampling': ident['negative_sampling'], 'test_accessed': False,
                                            'positive_sampling': 'one exact onset-minus-horizon anchor per positive stay',
                                            'splits': report})
        write_json(temporary / 'preflight.json', {'status': 'passed', 'source_preflight_inherited': True,
                                                'exact_anchor_and_negative_timestamp_audit': 'passed', 'test_accessed': False})
        files = {str(p.relative_to(temporary)): file_hash(p) for p in temporary.rglob('*') if p.is_file() and not p.is_symlink()}
        write_json(temporary / 'anchor_manifest.json', {'identity': identity, 'files': files, 'source_files': source_files})
        temporary.rename(output)
    finally:
        if temporary.exists(): shutil.rmtree(temporary)
    write_json(Path('artifacts/horizon_audits') / (output.name + '.json'), json.loads((output / 'audit.json').read_text()))
    return output
