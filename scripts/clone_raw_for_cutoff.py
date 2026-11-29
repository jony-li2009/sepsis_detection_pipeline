"""Reuse verified raw data and patient splits for discharge-cutoff preparation."""
import argparse
import json
import shutil
from pathlib import Path
from sepsis_rerun.common import load_config,digest,file_hash,write_json
from sepsis_rerun.sql import queries


def clone(source_config,target_config):
    source=Path(source_config['paths']['raw']);target=Path(target_config['paths']['raw'])
    if target.exists():raise ValueError('Destination already exists; choose a fresh raw version')
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest['config_id']!=digest(source_config):raise ValueError('Source config identity differs')
    canonical=queries(target_config)
    for name,info in manifest['tables'].items():
        if file_hash(source/(name+'.parquet'))!=info['sha256']:raise ValueError('Source checksum differs: '+name)
        if digest(canonical[name])!=info['sql_id']:raise ValueError('Raw extraction semantics differ: '+name)
    # Patient partitions can be shared only with the same seed and stay labels.
    if source_config['seed']!=target_config['seed']:raise ValueError('Patient split seed differs')
    target.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file() and path.name!='manifest.json':shutil.copy2(path,target/path.name)
    manifest['config_id']=digest(target_config)
    manifest['local_derivation']={'source_raw':str(source),'source_manifest_sha256':file_hash(source/'manifest.json'),
        'method':'Verified unchanged raw observations copied locally; discharge eligibility applied in preparation; no new BigQuery query'}
    write_json(target/'manifest.json',manifest)
    print('Copied verified raw observations and patient partitions:',target,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='configs/rerun.yaml')
    parser.add_argument('--config',default='configs/rerun.yaml')
    args=parser.parse_args()
    clone(load_config(args.source),load_config(args.config))
