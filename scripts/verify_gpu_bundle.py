"""Validate a GPU archive against its local sources and write a checksum manifest."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from sepsis_rerun.common import file_hash,load_config,write_json


def verify(config,archive_path,smoke_path,output):
    c=load_config(config);root=Path(c['paths']['processed']);names=set();verified=0
    with tarfile.open(archive_path,'r|gz') as archive:
        for member in archive:
            name=member.name;names.add(name)
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or 'credentials' in name.lower():raise ValueError('Forbidden archive path: '+name)
            if name.startswith(('data/raw/','archieve/','.venv')):raise ValueError('Forbidden bundled directory: '+name)
            if member.issym() or member.islnk():raise ValueError('Archive link: '+name)
            if not member.isfile():continue
            digest=hashlib.sha256();reader=archive.extractfile(member)
            for chunk in iter(lambda:reader.read(1048576),b''):digest.update(chunk)
            if digest.hexdigest()!=file_hash(path):raise ValueError('Bundled file differs: '+name)
            verified+=1
    for name in [str(config),str(root/'arrays/test/manifest.json'),'scripts/compare_lookbacks.py']:
        if name not in names:raise ValueError('Missing required member: '+name)
    m=json.loads((root/'manifest.json').read_text());smoke=json.loads(Path(smoke_path).read_text())
    if smoke['dataset_id']!=m['dataset_id']:raise ValueError('CPU verification belongs to another dataset')
    if json.loads((root/'preflight.json').read_text())['status']!='passed':raise ValueError('Data preflight failed')
    result={'file':str(archive_path),'bytes':Path(archive_path).stat().st_size,'sha256':file_hash(archive_path),
        'config':str(config),'dataset_id':m['dataset_id'],'split_id':m['split_id'],
        'definition':c['cohort']['definition'],'outcome_table':c['cohort']['outcome_table'],
        'encoder_bins':c['features']['min_encoder_length'],'vital_availability':c['features']['vital_availability'],
        'laboratory_availability':'storetime','lab_expiry_hours':c['features']['lab_lookback_hours'],
        'stage2_sampling':'every eligible post-lab bin with current Stage 1 latent',
        'forecast_cutoff':c['features'].get('forecast_cutoff','none'),
        'credentials_included':False,'raw_exports_included':False,'verified_files':verified,
        'verification':'Full gzip/tar stream validated; every regular file hash matched its local source',
        'unit_tests_passed':json.loads(Path('report/implementation_validation.json').read_text())['unit_tests_passed'],'real_data_preflight':'passed','real_data_cpu_smoke':str(smoke_path),'ready_for_gpu_validation':True,
        'full_gpu_training':'pending','lookback_selection':'pending validation comparison',
        'label_disagreement_audit':'report/precomputed_definition_comparison.json',
        'training_cohort':json.loads((root/'cohort_flow.json').read_text())}
    write_json(output,result)
    print('Verified',archive_path,verified,'files;',round(result['bytes']/1048576,1),'MiB',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/rerun.yaml')
    p.add_argument('--archive',required=True);p.add_argument('--smoke',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();verify(a.config,a.archive,a.smoke,a.output)
