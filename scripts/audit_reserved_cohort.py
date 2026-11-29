"""Verify stay-level reservation and record overlap for later challenge predictions."""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from sepsis_rerun.common import file_hash, load_config, write_json
from sepsis_rerun.reserve import reserved_stays


def audit():
    c = load_config('configs/rerun.yaml')
    held = reserved_stays(c)
    ids = pa.array(held.stay_id.to_list(), type=pa.int64())
    raw = Path(c['paths']['raw'])
    folder = Path(c['cohort']['reservation']['file']).parent
    provenance = json.loads((folder/'list_provenance.json').read_text())
    if file_hash(provenance['source']) != provenance['source_sha256']:
        raise ValueError('Label-disagreement source changed')
    for name, checksum in provenance['files'].items():
        if file_hash(folder/name) != checksum:
            raise ValueError('Reserved list changed: '+name)
    result = json.loads((folder/'manifest.json').read_text())
    for name, info in result['tables'].items():
        if file_hash(folder/(name+'.parquet')) != info['sha256']:
            raise ValueError('Reserved observations changed: '+name)
    for name in ['positive_stays', 'negative_stays', 'unknown_stays']:
        f = pd.read_parquet(raw/(name+'.parquet'))
        if f.stay_id.isin(held.stay_id).any():
            raise ValueError('Reserved stay entered primary label list: '+name)
    result['datasets'] = {}
    split_ids = set()
    for config in ['configs/rerun.yaml', 'configs/lookback_6bins.yaml']:
        settings = load_config(config)
        root = Path(settings['paths']['processed'])
        manifest = json.loads((root/'manifest.json').read_text())
        split_ids.add(manifest['split_id'])
        cohort = pd.read_parquet(root/'cohort.parquet')
        if cohort.stay_id.isin(held.stay_id).any():
            raise ValueError('Reserved stay entered primary feature cohort')
        counts = {}
        for split in ['train', 'validation', 'test']:
            path = root/'arrays'/split/'meta.parquet'
            rows = 0
            for batch in pq.ParquetFile(path).iter_batches(columns=['stay_id']):
                if pc.any(pc.is_in(batch.column(0), value_set=ids)).as_py():
                    raise ValueError('Reserved stay entered packed prediction samples')
                rows += len(batch)
            counts[split] = rows
        result['datasets'][config] = {
            'dataset_id': manifest['dataset_id'], 'split_id': manifest['split_id'],
            'primary_cohort': json.loads((root/'cohort_flow.json').read_text()),
            'stage1_windows': counts,
            'preflight': json.loads((root/'preflight.json').read_text())['status']}
        splits = pd.read_parquet(root/'patient_split.parquet')
        used = cohort[cohort.training_eligible].groupby('subject_id').size()
        overlap = held[['stay_id', 'subject_id']].merge(
            splits[['subject_id', 'split']].rename(columns={'split': 'primary_patient_split'}),
            how='left', on='subject_id', validate='many_to_one')
        overlap['other_model_eligible_stays'] = overlap.subject_id.map(used).fillna(0).astype(int)
        overlap['has_other_model_eligible_stay'] = overlap.other_model_eligible_stays > 0
        overlap.to_parquet(folder/f"patient_overlap_{settings['features']['min_encoder_length']}bins.parquet", index=False)
        overlap.to_csv(folder/f"patient_overlap_{settings['features']['min_encoder_length']}bins.csv", index=False)
        result['datasets'][config]['reserved_patient_overlap'] = {
            split: {'patients': int(g.subject_id.nunique()), 'reserved_stays': len(g)}
            for split, g in overlap[overlap.has_other_model_eligible_stay].groupby('primary_patient_split')}
    if len(split_ids) != 1:
        raise ValueError('Lookback patient partitions differ')
    result['verification'] = 'Reserved IDs absent from primary label lists, feature cohorts and all packed prediction samples; reserved observation checksums match; lookbacks share patient partitions'
    result['tests_on_reserved_cohort'] = 'Pending frozen-model prediction after primary selection; no clinical accuracy claim without an appropriate reference'
    write_json('report/reserved_cohort_review.json', result)
    text = [
        '# Reserved reconstruction-only stays', '',
        'Exactly **8,396 stays from 6,916 patients** are saved in `data/reserved/reconstruction_only/stays.csv` and `stays.parquet`. Selection is reconstructed-positive AND official-table-negative. The list is pinned by SHA256 in every current lookback configuration.', '',
        'The disputed stays have no primary outcome label. They are removed before patient splitting, feature engineering, training normalization, fitting, validation, test evaluation and lookback selection. The primary label exports contain 32,899 positives, 53,142 operational negatives and 21 unknown stays. Their patients’ other eligible stays remain included, following the user’s explicit choice of stay-only exclusion.', '',
        'The raw primary dataset is a verified local subset of the pre-reservation v4 exports. No new BigQuery query was needed. Future extraction SQL enforces the same saved-ID exclusion. Canonical SQL and actual local materialization provenance are retained separately in the manifest.', '',
        'Available reserved observations are stored separately: 7,126,931 vital aggregates, 440,504 lab observations and 411,375 lab timing rows. They cover the 8,139 reserved stays that met the source feature-export eligibility. All 8,396 stay IDs and ICU metadata are retained, including the 257 without exported observations. The original feature restrictions and six-hour history requirement still apply to future inference.', '',
        'Reconstruction onset is a separate reference timestamp, not an adjudicated clinical event. Reserved vitals extend through discharge; future pre-onset analysis must explicitly cut prediction times using a stated reference. Use the selected model’s frozen weights, feature mapping and training-only normalization. Do not fit or select anything on the reserved data. Building normalized inference windows and producing model predictions are deferred until a model exists.', '',
        '## Patient overlap', '',
        'The eligible primary population retains 4,166 other stays from 2,200 of the reserved patients. Some of those stays fail later history/vital eligibility. `patient_overlap_12bins.csv` and `patient_overlap_6bins.csv` record each reserved stay’s primary patient partition and count of other model-eligible stays. Later challenge predictions must distinguish patients represented in training, validation or primary test from those absent from model development. This is a stay-level challenge analysis; it is not automatically an independent patient test cohort.', '',
        '## Regenerated primary populations', '',
        '| History | Positive stays | Negative stays | Total stays | Stage 1 inference windows |',
        '| --- | --- | --- | --- | --- |',
    ]
    for config, info in result['datasets'].items():
        flow = info['primary_cohort']
        hours = load_config(config)['features']['min_encoder_length'] * .5
        text.append(f"| {hours:g} hours | {flow['final_positive_stays']:,} | {flow['final_negative_stays']:,} | {flow['final_stays']:,} | {sum(info['stage1_windows'].values()):,} |")
    text += ['', 'Both histories share patient partitions. Historical reports and provenance are retained after cleanup of superseded bulk datasets and bundles. V7 restores every known pre-onset positive window and retains discharge eligibility only for controls. Use `sepsis_gpu_bundle_known_onset.tar.gz` and `sepsis_gpu_bundle_known_onset_lookback6bins.tar.gz`.', '', result['verification']+'.', '']
    Path('report/reserved_cohort_review.md').write_text('\n'.join(text))
    print(result['verification'], flush=True)


if __name__ == '__main__':
    audit()
