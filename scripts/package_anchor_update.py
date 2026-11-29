#!/usr/bin/env python3
"""Package code and development positive histories; omit credentials and checkpoints."""
import json
import os
from pathlib import Path
import tarfile
from sepsis_rerun.common import file_hash,write_json


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    files=sorted(Path('src/sepsis_rerun').glob('*.py'))
    files += [Path('scripts')/name for name in [
        'train_local.py','train_distributed.py','run_kaggle_ddp.sh','setup_kaggle.sh',
        'prepare_horizon_experiment.py','evaluate_validation.py','evaluate_rolling.py',
        'plot_validation_review.py','anchor_code_update.py']]
    files += [Path('notebooks/kaggle_onset_anchored_experiment.md')]
    files += sorted(Path('data/anchored_inputs/lookback6h').glob('*'))
    required=Path('data/anchored_inputs/lookback6h/manifest.json')
    if not required.is_file():raise ValueError('Complete exact positive feature cache first')
    marker=json.loads(required.read_text())
    if file_hash(required.parent/'positive_histories.parquet')!=marker['sha256']:
        raise ValueError('Positive cache checksum mismatch')
    if any(p.is_symlink() or not p.is_file() or 'partial' in p.name for p in files):
        raise ValueError('Bundle inputs must be complete regular files')
    manifest={'protocol':'one exact onset-minus-horizon positive per stay; all eligible negative-stay windows',
              'files':{str(p):file_hash(p) for p in files},'test_accessed':False,
              'requires_existing_gpu_data_bundle':True,'contains_credentials':False,'contains_checkpoints':False}
    root=Path('artifacts');root.mkdir(exist_ok=True)
    manifest_path=root/'sepsis_onset_anchored_update_manifest.json';write_json(manifest_path,manifest)
    helper=root/'apply_sepsis_anchor_update.py'
    helper.write_text(Path('scripts/anchor_code_update.py').read_text())
    archive=root/'sepsis_onset_anchored_update.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in files:tar.add(p,arcname=str(p),recursive=False)
        tar.add(manifest_path,arcname=manifest_path.name,recursive=False)
        tar.add(helper,arcname=helper.name,recursive=False)
    sha=file_hash(archive)
    archive.with_suffix(archive.suffix+'.sha256').write_text(sha+'  '+archive.name+'\n')
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha,'files':len(files)+2},indent=2))


if __name__=='__main__':main()
