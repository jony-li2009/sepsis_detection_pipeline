#!/usr/bin/env python3
"""Package verified v9 source features and training code for a fresh Kaggle run."""
import hashlib
import json
import os
from pathlib import Path
import tarfile

from sepsis_rerun.common import file_hash, load_config, write_json


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    config = Path('configs/minimum_vitals_v9_6h.yaml')
    c = load_config(config); root = Path(c['paths']['processed'])
    current = json.loads(Path('report/latest_training_data.json').read_text())
    specialist = Path(current['data_root'])
    marker = json.loads((specialist/'lead_time_manifest.json').read_text())
    base = json.loads((root/'manifest.json').read_text())
    if current['source_config'] != str(config) or current['required_history_vitals'] != c['features']['required_history_vitals']:
        raise ValueError('Current data pointer differs from the requested v9 package')
    if base['dataset_id'] != marker['identity']['source_dataset_id']:
        raise ValueError('Source/specialist identity mismatch')
    # Exact source files let the CPU rebuild the same specialist identities.
    files = [root/name for name in marker['source_files']]
    for name, expected in marker['source_files'].items():
        if file_hash(root/name) != expected: raise ValueError('Source data changed: '+name)
    files += [root/name for name in ['manifest.json','normalization.json','preflight.json',
                                     'cohort.parquet','patient_split.parquet','patient_split.json',
                                     'cohort_flow.json','cohort_by_split.csv','stay_labels_manifest.json']]
    files += sorted(Path('src/sepsis_rerun').glob('*.py'))
    files += [Path('scripts')/name for name in ['train_local.py','train_distributed.py',
               'run_kaggle_ddp.sh','setup_kaggle.sh','kaggle_workspace.py','verify_v9_bundle.py',
               'prepare_lead_time_data.py','prepare_horizon_experiment.py','evaluate_validation.py',
               'plot_validation_review.py','audit_negative_sampling.py']]
    files += [Path('pyproject.toml'), Path('README.md'), config, Path('configs/lightning_constraints.txt'),
              Path('notebooks/kaggle_v9_per_stay_head.ipynb'), Path('notebooks/kaggle_v9_setup.md')]
    files += [Path('report')/name for name in ['latest_training_data.json','lead_time_data_decision.md',
              'minimum_vitals_impact.json','minimum_vitals_impact.md','minimum_vitals_summary.csv',
              'minimum_vitals_per_head.csv','reconstructed_cohort_v8.json','reconstructed_cohort_v8.md',
              'lead_time_data_6h.json','lead_time_counts_6h.csv','sepsis_rerun_checklist.yaml',
              'negative_sampling_decision.md','negative_sampling_counts.csv','negative_sampling_epoch_examples.csv']]
    files += sorted(Path('vendor/mimic-code').glob('*'))
    files = sorted(set(files))
    for path in files:
        if not path.is_file() or path.is_symlink() or path.is_absolute() or '..' in path.parts:
            raise ValueError('Bundle inputs must be complete regular project files: '+str(path))
        if 'credentials' in str(path).lower() or str(path).startswith(('archieve/','data/raw/','runs/','artifacts/')):
            raise ValueError('Forbidden package input: '+str(path))
        if '/arrays/test/' in str(path): raise ValueError('Test feature arrays are outside this training package')
    manifest = {'version': 1, 'purpose': 'Fresh v9 one-hour specialist pilot, then six-hour specialist comparison',
                'source_config': str(config), 'rolling_feature_root': str(root),
                'source_dataset_id': base['dataset_id'], 'specialist_dataset_id': current['dataset_id'],
                'projection_dataset_ids': {h:r['dataset_id'] for h,r in current['projections'].items()},
                'required_history_vitals': c['features']['required_history_vitals'], 'lookback_hours': 6,
                'overlap_bins': 0, 'contains_credentials': False, 'contains_raw_exports': False,
                'test_feature_arrays_included': False,
                'stage2_source_note': 'Original checksummed snapshot shards retain all split metadata; preparation selects train/validation only',
                'remote_training': {'horizons_first': [1], 'horizons_later': [6], 'global_batch_size': 1024,
                                    'workers_per_gpu': 2, 'epochs': 30, 'early_stopping': False,
                                    'negative_sampling':'per_stay_head','prefix':'v9psh'},
                'files': {str(path): file_hash(path) for path in files}}
    manifest_path = Path('sepsis_v9_bundle_manifest.json'); write_json(manifest_path, manifest)
    out = Path('artifacts/sepsis_gpu_bundle_v9_per_stay_head.tar.gz'); out.parent.mkdir(exist_ok=True)
    partial = out.with_suffix('.partial')
    with tarfile.open(partial, 'w:gz', compresslevel=1) as archive:
        for path in files + [manifest_path]: archive.add(path, arcname=str(path), recursive=False)
    expected = {**manifest['files'], str(manifest_path): file_hash(manifest_path)}
    seen = set()
    with tarfile.open(partial, 'r|gz') as archive:
        for member in archive:
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise ValueError('Unexpected or duplicate archive member')
            digest = hashlib.sha256(); reader = archive.extractfile(member)
            for chunk in iter(lambda: reader.read(1048576), b''): digest.update(chunk)
            if digest.hexdigest() != expected[member.name]: raise ValueError('Archive content mismatch: '+member.name)
            seen.add(member.name)
    if seen != set(expected): raise ValueError('Archive incomplete')
    partial.replace(out)
    sha = file_hash(out); Path(str(out)+'.sha256').write_text(sha+'  '+out.name+'\n')
    result = {'archive': str(out), 'bytes': out.stat().st_size, 'sha256': sha, 'verified_files': len(seen),
              'uncompressed_file_bytes': sum(p.stat().st_size for p in files+[manifest_path]),
              'dataset_id': current['dataset_id'], 'all_archive_file_hashes_verified': True,
              'contains_credentials': False, 'contains_raw_exports': False, 'gpu_training_started': False}
    write_json('artifacts/sepsis_v9_per_stay_head_package_receipt.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
