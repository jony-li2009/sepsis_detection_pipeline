"""Restore the verified official SQL cohort using existing local observations."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import digest, file_hash, write_json


def extend_patient_split(cohort, previous, seed):
    """Keep every existing assignment; stratify only newly eligible patients."""
    if previous.subject_id.duplicated().any() or not previous.split.isin(['train', 'validation', 'test']).all():
        raise ValueError('Invalid prior patient split')
    patients = cohort.groupby('subject_id').positive.max().sort_index().astype(int)
    old = previous.set_index('subject_id').split
    assigned = patients.index.to_series().map(old)
    rng = np.random.default_rng(seed)
    for _, group in patients[assigned.isna()].groupby(patients):
        ids = rng.permutation(group.index.to_numpy())
        a = int(.70 * len(ids)); b = int(.15 * len(ids))
        for name, subset in [('train', ids[:a]), ('validation', ids[a:a+b]), ('test', ids[a+b:])]:
            assigned.loc[subset] = name
    result = pd.DataFrame({'subject_id': patients.index, 'split': assigned.to_numpy(),
                           'patient_positive': patients.to_numpy()})
    shared = result[result.subject_id.isin(old.index)]
    if not shared.split.eq(shared.subject_id.map(old)).all() or result.split.isna().any():
        raise ValueError('Existing patients moved or new patients are missing')
    return result


def filter_observations(frame, cohort, kind):
    """Discard incomplete onset-crossing bins; retain lab rows for as-of selection."""
    eligible = cohort[cohort.exclusion_reason.eq('eligible')].set_index('stay_id')
    frame = frame[frame.stay_id.isin(eligible.index)].copy()
    if kind == 'vitals':
        intime = frame.stay_id.map(eligible.intime)
        outtime = frame.stay_id.map(eligible.outtime)
        onset = frame.stay_id.map(eligible.onset_time)
        end = intime + pd.to_timedelta(frame.bin_index * 30, unit='min')
        keep = (frame.bin_index >= 1) & (end <= outtime) & (onset.isna() | (end < onset))
        frame = frame[keep].copy()
        if ((frame.max_available_time > end[keep]) | (frame.max_charttime > end[keep])).any():
            raise ValueError('Vital observation occurs after its bin endpoint')
    elif kind == 'lab_timing':
        frame['onset_time'] = frame.stay_id.map(eligible.onset_time)
    elif kind != 'labs':
        raise ValueError('Unknown observation kind')
    return frame


def restore(c, prior_config, official_config, reserved_root):
    """Produce a new immutable raw version without querying BigQuery."""
    from .extract import save_stay_labels
    from .reuse import merge_observations
    from .sql import queries

    root = Path(c['paths']['raw'])
    primary = Path(prior_config['paths']['raw'])
    official = Path(official_config['paths']['raw'])
    reserved = Path(reserved_root)
    if c['cohort'].get('definition') != 'official_mimic' or c['cohort'].get('reservation'):
        raise ValueError('Reconstruction must be primary without a reserved exclusion')
    for key in ['minimum_age', 'minimum_los_hours', 'maximum_los_hours', 'require_sofa_coverage',
                'require_all_vitals', 'official_commit', 'official_sql', 'onset_selection', 'sepsis_specimens']:
        if c['cohort'][key] != official_config['cohort'][key] or c['cohort'][key] != prior_config['cohort'][key]:
            raise ValueError('Cohort protocol changed: ' + key)
    if c['features'] != prior_config['features'] or c['bigquery'] != prior_config['bigquery']:
        raise ValueError('Current feature protocol or data sources changed')
    manifests = {p: json.loads((p/'manifest.json').read_text()) for p in [primary, official, reserved]}
    source_files = {}
    for p, names in [(official, ['cohort']), (primary, ['cohort', 'vitals', 'labs', 'lab_timing']),
                     (reserved, ['cohort', 'vitals', 'labs', 'lab_timing'])]:
        for name in names:
            path = p / (name + '.parquet'); sha = file_hash(path)
            if sha != manifests[p]['tables'][name]['sha256']:
                raise ValueError('Source checksum mismatch: ' + str(path))
            source_files[str(path)] = sha
    for name in ['patient_split.parquet', 'patient_split.json', 'definition_membership_comparison.parquet']:
        source_files[str(primary/name)] = file_hash(primary/name)
    canonical = queries(c)
    if manifests[official]['tables']['cohort']['sql_id'] != digest(canonical['cohort']):
        raise ValueError('Saved reconstruction does not match the pinned official cohort SQL')
    expected_comparison = json.loads(Path('report/precomputed_definition_comparison.json').read_text())
    if source_files[str(primary/'definition_membership_comparison.parquet')] != expected_comparison['comparison_sha256']:
        raise ValueError('Comparison checksum mismatch')
    identity = {'config_id': digest(c), 'sources': source_files, 'method_version': 1}
    if (root/'manifest.json').exists():
        m = json.loads((root/'manifest.json').read_text())
        if m['local_derivation']['identity'] != identity:
            raise ValueError('Existing restored dataset differs')
        for name, info in m['tables'].items():
            if file_hash(root/(name+'.parquet')) != info['sha256']:
                raise ValueError('Restored data checksum mismatch')
        print('Verified existing reconstructed raw dataset', flush=True)
        return m
    if root.exists():
        raise ValueError('Incomplete raw version exists; inspect it before retrying')

    cohort = pd.read_parquet(official/'cohort.parquet').sort_values('stay_id').reset_index(drop=True)
    prior = pd.read_parquet(primary/'cohort.parquet').set_index('stay_id').loc[cohort.stay_id]
    indexed = cohort.set_index('stay_id')
    for col in ['subject_id', 'hadm_id', 'intime', 'outtime', 'age', 'gender', 'icu_type',
                'admission_type', 'anchor_year_group', 'sofa_rows']:
        a, b = indexed[col], prior[col]
        if not (a.eq(b) | (a.isna() & b.isna())).all():
            raise ValueError('Stay metadata differs: ' + col)
    comparison = pd.read_parquet(primary/'definition_membership_comparison.parquet').set_index('stay_id').loc[indexed.index]
    a, b = indexed.positive, comparison.reconstructed_positive
    if not (a.eq(b) | (a.isna() & b.isna())).all():
        raise ValueError('Reconstructed membership differs from audited comparison')
    a, b = indexed.onset_time, comparison.reconstructed_onset_time
    if not (a.eq(b) | (a.isna() & b.isna())).all():
        raise ValueError('Reconstructed onset differs from audited comparison')
    held = pd.read_parquet(reserved/'cohort.parquet')
    restored = set(cohort.loc[cohort.exclusion_reason.eq('eligible'), 'stay_id']) - set(prior.index[prior.exclusion_reason.eq('eligible')])
    available = set(held.loc[held.source_exclusion_reason.eq('eligible'), 'stay_id'])
    if not restored <= available:
        raise ValueError('Newly eligible stays lack complete source export coverage')
    if set(cohort.loc[cohort.positive.eq(0), 'stay_id']) != set(prior.index[prior.positive.eq(0)]):
        raise ValueError('Negative cohort membership unexpectedly changed')

    root.mkdir(parents=True)
    shutil.copy2(official/'cohort.parquet', root/'cohort.parquet')
    shutil.copy2(official/'source_schema.json', root/'source_schema.json')
    shutil.copy2(primary/'definition_membership_comparison.parquet', root/'definition_membership_comparison.parquet')
    manifest = {'config_id': digest(c), 'tables': {}, 'local_derivation': {
        'identity': identity, 'new_bigquery_queries': 0,
        'method': 'Verified saved official SQL labels; primary and formerly reserved observations merged locally',
        'vital_cutoff': 'Only complete ICU-relative bins ending strictly before selected onset; no onset-shifted bins',
        'lab_policy': 'Raw lab observations retained for as-of selection and audit; model snapshots obey onset and 24h expiry',
        'restored_sql_eligible_stays': len(restored),
        'official_query_export': manifests[official]['tables']['cohort']}}
    for name, keys in [('vitals', ['stay_id', 'bin_index', 'variable']),
                       ('labs', ['stay_id', 'storetime', 'labevent_id']),
                       ('lab_timing', ['stay_id', 'charttime', 'labevent_id'])]:
        temporary = []
        for prefix, source in [('primary', primary), ('restored', reserved)]:
            path = root / (prefix + '-' + name + '.partial.parquet')
            schema = pq.read_schema(source/(name+'.parquet'))
            with pq.ParquetWriter(path, schema, compression='zstd') as writer:
                for batch in pq.ParquetFile(source/(name+'.parquet')).iter_batches(batch_size=100000):
                    f = filter_observations(batch.to_pandas(), cohort, name)
                    writer.write_table(pa.Table.from_pandas(f, schema=schema, preserve_index=False))
            temporary.append(path)
        count = merge_observations(temporary[0], temporary[1], root/(name+'.parquet'), [], keys)
        for path in temporary: path.unlink()
        manifest['tables'][name] = {'rows': count, 'sha256': file_hash(root/(name+'.parquet')),
                                    'sql_id': digest(canonical[name]),
                                    'materialization': 'Verified local reuse; complete-bin vital cutoff applied locally'}
        print('Restored', name, count, 'rows', flush=True)
    manifest['tables']['cohort'] = dict(manifests[official]['tables']['cohort'])
    for name, sql in canonical.items(): (root/(name+'.sql')).write_text(sql)
    save_stay_labels(root, c)
    pool = cohort[cohort.exclusion_reason.eq('eligible')]
    previous = pd.read_parquet(primary/'patient_split.parquet')
    split = extend_patient_split(pool, previous, c['seed'])
    split.to_parquet(root/'patient_split.parquet', index=False)
    patients = pool.groupby('subject_id').positive.max().sort_index()
    write_json(root/'patient_split.json', {
        'seed': c['seed'], 'cohort_id': digest([(int(i), int(v)) for i, v in patients.items()]),
        'split_id': digest(list(split.itertuples(index=False, name=None))),
        'previous_split_file': str(primary/'patient_split.parquet'),
        'previous_split_sha256': source_files[str(primary/'patient_split.parquet')],
        'preserved_patients': int(split.subject_id.isin(previous.subject_id).sum()),
        'new_patients': int((~split.subject_id.isin(previous.subject_id)).sum()),
        'policy': 'Preserve existing assignments; stratify only new patients with the fixed seed'})
    write_json(root/'feature_reuse.json', manifest['local_derivation'])
    write_json(root/'manifest.json', manifest)
    return manifest
