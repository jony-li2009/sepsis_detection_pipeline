"""Remove explicitly superseded bulk files, retaining current data and audit metadata."""
import argparse
import json
import shutil
from pathlib import Path

from sepsis_rerun.common import file_hash, load_config, write_json


LEGACY = [
    'sepsis_rerun_v2', 'sepsis_rerun_v2_blood',
    'sepsis_rerun_v3_official_charttime', 'sepsis_rerun_v3_official_charttime_lookback6',
    'sepsis_rerun_v4_precomputed_charttime', 'sepsis_rerun_v4_precomputed_charttime_lookback6',
    'sepsis_rerun_v5_reserved_charttime', 'sepsis_rerun_v5_reserved_charttime_lookback6',
    'sepsis_rerun_v6_discharge_cutoff_charttime', 'sepsis_rerun_v6_discharge_cutoff_charttime_lookback6',
]
CURRENT_BUNDLES = {
    Path('artifacts/sepsis_gpu_bundle_known_onset.tar.gz'),
    Path('artifacts/sepsis_gpu_bundle_known_onset_lookback6bins.tar.gz'),
}
LEGACY_BUNDLES = [
    'sepsis_gpu_bundle.tar.gz', 'sepsis_gpu_bundle_all_specimens.tar.gz',
    'sepsis_gpu_bundle_official.tar.gz', 'sepsis_gpu_bundle_lookback6bins.tar.gz',
    'sepsis_gpu_bundle_precomputed.tar.gz', 'sepsis_gpu_bundle_precomputed_lookback6bins.tar.gz',
    'sepsis_gpu_bundle_reserved.tar.gz', 'sepsis_gpu_bundle_reserved_lookback6bins.tar.gz',
    'sepsis_gpu_bundle_discharge_cutoff.tar.gz', 'sepsis_gpu_bundle_discharge_cutoff_lookback6bins.tar.gz',
]


def files(path):
    return sorted(p for p in (path.rglob('*') if path.is_dir() else [path]) if p.is_file())


def cleanup(execute=False):
    workspace = Path.cwd().resolve()
    if not (workspace/'pyproject.toml').is_file():
        raise ValueError('Run from the sepsis project root')
    record_path = Path('report/storage_cleanup_plan.json')
    completed = record_path.exists() and json.loads(record_path.read_text()).get('status') == 'completed'
    if execute and completed:
        raise ValueError('This version-specific cleanup is already complete; preserve its record and review any future deletion separately')
    protected = {Path('data/reserved/reconstruction_only')}
    for config in ['configs/rerun.yaml', 'configs/lookback_6bins.yaml']:
        c = load_config(config)
        root = Path(c['paths']['processed'])
        protected.update([Path(c['paths']['raw']), root])
        for path in [root/'preflight.json', root/'arrays/test/manifest.json', root/'previous_forecast_reference.json']:
            if not path.is_file():
                raise ValueError('Current dataset or compact audit reference is incomplete: '+str(path))
        if json.loads((root/'preflight.json').read_text())['status'] != 'passed':
            raise ValueError('Current data preflight failed')
    targets = []
    old_roots = []
    for name in LEGACY:
        processed = Path('data/processed')/name
        raw = Path('data/raw')/name
        old_roots.extend(p for p in [processed, raw] if p.exists())
        targets.extend(processed/sub for sub in ['stage1', 'stage2_events', 'stage2_grid', 'arrays'] if (processed/sub).exists())
        if raw.exists():
            for folder in [raw, raw/'supplementary_exports']:
                targets.extend(folder/(table+'.parquet') for table in ['vitals', 'labs', 'lab_timing'] if (folder/(table+'.parquet')).exists())
    targets.extend(Path('artifacts')/name for name in LEGACY_BUNDLES if (Path('artifacts')/name).is_file())
    forbidden = protected | CURRENT_BUNDLES | {Path('archieve'), Path('report'), Path('configs'), Path('src'), Path('.venv-train')}
    inventory = []
    for path in targets:
        resolved = path.resolve()
        if not resolved.is_relative_to(workspace) or path.is_symlink():
            raise ValueError('Unsafe cleanup path: '+str(path))
        for keep in forbidden:
            if resolved.is_relative_to(keep.resolve()) or keep.resolve().is_relative_to(resolved):
                raise ValueError('Cleanup intersects retained path: '+str(path))
        members = files(path)
        if path.is_dir() and any(p.is_symlink() for p in path.rglob('*')):
            raise ValueError('Symlink within cleanup target: '+str(path))
        inventory.append({'path':str(path), 'bytes':sum(p.stat().st_size for p in members),
                          'allocated_bytes':sum(p.stat().st_blocks*512 for p in members),
                          'files':[{'path':str(p), 'bytes':p.stat().st_size} for p in members]})
    plan = {'authorization':'User requested cleanup of old useless data', 'date':'2026-10-03',
            'status':'planned', 'targets':inventory, 'protected_data_roots':sorted(map(str, protected)),
            'retained_current_bundles':sorted(map(str, CURRENT_BUNDLES)),
            'retained_materials':'All source code, credentials, original archive, manuscript, reports, SQL, historical cohort metadata, configurations and environments',
            'allocated_bytes_to_remove':sum(x['allocated_bytes'] for x in inventory)}
    write_json('report/storage_cleanup_preview.json' if completed else record_path, plan)
    print('Cleanup plan:',len(inventory),'targets;',round(plan['allocated_bytes_to_remove']/2**30,2),'GiB',flush=True)
    if not execute:
        return
    snapshots = {str(p):file_hash(p) for root in sorted(protected) for p in files(root)}
    write_json('report/storage_cleanup_protected_checksums.json', snapshots)
    for item in inventory:
        path = Path(item['path'])
        # The deletion set is fixed; never expand it while executing.
        actual = {str(p):p.stat().st_size for p in files(path)}
        if actual != {p['path']:p['bytes'] for p in item['files']}:
            raise ValueError('Cleanup target changed after inventory: '+str(path))
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        print('Removed',path,flush=True)
    for root in old_roots:
        write_json(root/'cleanup_status.json', {'status':'Superseded bulk observations/features/arrays removed by user request',
                   'retained':'Original manifests, SQL, cohort/label/split metadata, normalization statistics and reports',
                   'cleanup_record':'report/storage_cleanup_plan.json'})
    for name in ['bundle_manifest.json', 'bundle_manifest_all_specimens.json', 'bundle_manifest_official.json',
                 'bundle_manifest_lookback6bins.json', 'bundle_manifest_precomputed.json',
                 'bundle_manifest_precomputed_lookback6bins.json', 'bundle_manifest_reserved.json',
                 'bundle_manifest_reserved_lookback6bins.json', 'bundle_manifest_discharge_cutoff.json',
                 'bundle_manifest_discharge_cutoff_lookback6bins.json']:
        path = Path('artifacts')/name
        if path.exists():
            old = json.loads(path.read_text())
            old.update(local_archive_status='Removed during authorized cleanup; historical checksum retained',
                       ready_for_gpu_validation=False, primary=False)
            write_json(path, old)
    for filename, checksum in snapshots.items():
        if file_hash(filename) != checksum:
            raise ValueError('Retained data changed: '+filename)
    if not Path('archieve/gbq_credentials.json').is_file():
        raise ValueError('Credential file missing')
    plan.update(status='completed', protected_files_verified=len(snapshots), retained_data_checksums='All unchanged')
    write_json('report/storage_cleanup_plan.json', plan)
    print('Retained data verified unchanged:',len(snapshots),'files',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Execute the explicit inventory; default only writes the plan')
    cleanup(parser.parse_args().execute)
