"""Quarantine a pinned label-disagreement cohort before any model development."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import digest, file_hash, write_json


def reserved_stays(c):
    rule = c['cohort'].get('reservation')
    if not rule:
        return pd.DataFrame(columns=['stay_id', 'subject_id'])
    path = Path(rule['file'])
    if file_hash(path) != rule['sha256']:
        raise ValueError('Reserved stay list checksum differs')
    frame = pd.read_parquet(path)
    if frame.stay_id.isna().any() or frame.stay_id.duplicated().any():
        raise ValueError('Reserved stay list must contain unique, nonnull stay IDs')
    if len(frame) != rule['stays'] or frame.subject_id.isna().any():
        raise ValueError('Reserved stay list count or patient IDs differ')
    return frame


def reservation_masks(frame, c):
    held = reserved_stays(c)
    stays = frame.stay_id.isin(held.stay_id)
    patients = (frame.subject_id.isin(held.subject_id) & ~stays
                if c['cohort'].get('reservation', {}).get('exclude_other_patient_stays', False)
                else pd.Series(False, index=frame.index))
    return stays, patients


def apply_reservation(frame, c):
    frame = frame.copy()
    stays, patients = reservation_masks(frame, c)
    if c['cohort'].get('reservation'):
        frame['is_reserved_stay'] = stays
        frame['is_reserved_patient'] = frame.subject_id.isin(reserved_stays(c).subject_id)
    # Do not manufacture negative labels for the unresolved stays.
    frame.loc[stays, 'positive'] = float('nan')
    frame.loc[stays, 'onset_time'] = pd.NaT
    frame.loc[stays, 'label_status'] = 'reserved_reconstruction_only'
    frame.loc[stays, 'exclusion_reason'] = 'reserved_reconstruction_only'
    frame.loc[patients, 'exclusion_reason'] = 'reserved_patient'
    return frame


def assert_primary_isolation(frame, c):
    stays, patients = reservation_masks(frame, c)
    if (stays | patients).any():
        raise ValueError('Reserved stays/patients entered the primary model population')


def filter_observations(source, destinations):
    """Partition a sorted export without changing observation values or ordering."""
    schema = pq.ParquetFile(source).schema_arrow
    counts = {name: 0 for name in destinations}
    writers = {name: pq.ParquetWriter(path, schema, compression='zstd')
               for name, (path, ids) in destinations.items()}
    ids = {name: pa.array(sorted(keep), type=pa.int64())
           for name, (path, keep) in destinations.items()}
    try:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=100000):
            table = pa.Table.from_batches([batch])
            for name, writer in writers.items():
                selected = table.filter(pc.is_in(table['stay_id'], value_set=ids[name]))
                if len(selected):
                    writer.write_table(selected)
                    counts[name] += len(selected)
    finally:
        for writer in writers.values():
            writer.close()
    return counts


def materialize_reserved_version(source_config, target_config, reserved_root):
    """Derive a primary subset and separate future-use observations entirely locally."""
    from .extract import save_stay_labels
    from .sql import queries

    source = Path(source_config['paths']['raw'])
    target = Path(target_config['paths']['raw'])
    held_root = Path(reserved_root)
    if target.exists() or (held_root / 'manifest.json').exists():
        raise ValueError('Choose fresh reservation export directories')
    for group in ['features', 'bigquery']:
        if source_config[group] != target_config[group]:
            raise ValueError('Observation settings differ: ' + group)
    old_rules = {k: v for k, v in target_config['cohort'].items() if k != 'reservation'}
    if source_config['cohort'] != old_rules:
        raise ValueError('Only the reservation rule may change in a local subset')
    prior = json.loads((source / 'manifest.json').read_text())
    if prior['config_id'] != digest(source_config):
        raise ValueError('Source config does not match the saved exports')
    for name, info in prior['tables'].items():
        if file_hash(source / (name + '.parquet')) != info['sha256']:
            raise ValueError('Source export checksum differs: ' + name)
        if info['sql_id'] != digest(queries(source_config)[name]):
            raise ValueError('Source SQL identity differs: ' + name)
    original = pd.read_parquet(source / 'cohort.parquet')
    held = reserved_stays(target_config)
    if not set(held.stay_id) <= set(original.stay_id):
        raise ValueError('Reserved IDs are absent from source cohort')
    subjects = original.set_index('stay_id').subject_id.reindex(held.stay_id).to_numpy()
    if not (subjects == held.subject_id.to_numpy()).all():
        raise ValueError('Reserved patient identities differ')
    source_eligible = set(original.loc[original.exclusion_reason == 'eligible', 'stay_id'])
    cohort = apply_reservation(original, target_config)
    primary = cohort[cohort.exclusion_reason == 'eligible']
    assert_primary_isolation(primary, target_config)
    primary_ids = set(primary.stay_id)
    if not primary_ids <= source_eligible:
        raise ValueError('Local reuse cannot add previously unexported stays')
    target.mkdir(parents=True)
    held_root.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(target / 'cohort.parquet', index=False, compression='zstd')
    canonical = queries(target_config)
    manifest = {'config_id': digest(target_config), 'tables': {}}
    held_manifest = {
        'purpose': 'Reserved for prediction after model and lookback selection are locked',
        'clinical_sepsis_status': 'unresolved; reconstruction is a reference, not adjudicated truth',
        'model_development_allowed': False,
        'exclusion_rule': target_config['cohort']['reservation'],
        'source_config': source_config,
        'reserved_stays': len(held), 'reserved_patients': int(held.subject_id.nunique()),
        'source_feature_eligible_stays': len(set(held.stay_id) & source_eligible),
        'tables': {},
        'inference_policy': 'Use primary training normalization and frozen checkpoints; no fitting or selection on this cohort',
        'observation_scope': 'Vitals through ICU discharge; labs over the ICU interval and 24h before admission. Reference onset is separate; prediction cutoffs are chosen explicitly at future inference.',
    }
    for name in ['cohort', 'vitals', 'labs', 'lab_timing']:
        src = source / (name + '.parquet')
        dest = target / (name + '.parquet')
        if name == 'cohort':
            count = len(cohort)
        else:
            reserved_dest = held_root / (name + '.parquet')
            counts = filter_observations(src, {
                'primary': (dest, primary_ids), 'reserved': (reserved_dest, set(held.stay_id))})
            count = counts['primary']
            held_manifest['tables'][name] = {
                'rows': counts['reserved'], 'sha256': file_hash(reserved_dest),
                'source_file': str(src), 'source_sha256': prior['tables'][name]['sha256']}
        (target / (name + '.sql')).write_text(canonical[name])
        manifest['tables'][name] = {
            'rows': count, 'sha256': file_hash(dest), 'sql_id': digest(canonical[name]),
            'materialization': 'Local reservation/subset of verified exports; no new BigQuery job',
            'source_file': str(src), 'source_export': prior['tables'][name]}
        print('Saved', name, count, 'primary rows', flush=True)
    # Keep reference onset and original source labels separate from primary outcomes.
    details = original[original.stay_id.isin(held.stay_id)].merge(
        held[['stay_id', 'reconstructed_onset_time']], on='stay_id', validate='one_to_one')
    details = details.rename(columns={'positive': 'table_positive', 'onset_time': 'table_onset_time',
                                     'exclusion_reason': 'source_exclusion_reason'})
    details['clinical_sepsis_status'] = 'unresolved'
    details['model_development_allowed'] = False
    details.to_parquet(held_root / 'cohort.parquet', index=False, compression='zstd')
    held_manifest['tables']['cohort'] = {'rows': len(details), 'sha256': file_hash(held_root / 'cohort.parquet')}
    for filename in ['source_schema.json', 'definition_membership_comparison.parquet']:
        if (source / filename).exists():
            shutil.copy2(source / filename, target / filename)
    stays, patients = reservation_masks(original, target_config)
    held_manifest['other_patient_stays_excluded'] = int(patients.sum())
    held_manifest['eligible_other_patient_stays_excluded'] = int((patients & (original.exclusion_reason == 'eligible')).sum())
    overlap = primary[primary.subject_id.isin(held.subject_id)]
    held_manifest['primary_patient_overlap'] = {
        'patients': int(overlap.subject_id.nunique()), 'eligible_other_stays': len(overlap),
        'interpretation': 'Future use is a stay-level challenge analysis, not an independent patient test cohort, when overlapping patients contribute to training or validation'}
    write_json(target / 'manifest.json', manifest)
    write_json(held_root / 'manifest.json', held_manifest)
    write_json(target / 'reservation_manifest.json', held_manifest)
    save_stay_labels(target, target_config)
    return held_manifest
