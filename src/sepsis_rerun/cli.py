import argparse
import copy
import json
import tarfile
from pathlib import Path
from .common import load_config, write_json


def main():
    p=argparse.ArgumentParser(description='Auditable local data preparation and remote GPU experiments')
    p.add_argument('--config',default='configs/rerun.yaml')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('probe');q=sub.add_parser('extract');q.add_argument('--dry-run',action='store_true');q.add_argument('--cohort-only',action='store_true')
    sub.add_parser('prepare');sub.add_parser('preflight');sub.add_parser('pack')
    q=sub.add_parser('train');q.add_argument('--model',choices=['stage1','stage2','lstm','single_tft'],required=True)
    q.add_argument('--run-id',required=True);q.add_argument('--cache');q.add_argument('--resume',action='store_true')
    q=sub.add_parser('cache');q.add_argument('--checkpoint',required=True);q.add_argument('--output',required=True)
    q=sub.add_parser('evaluate');q.add_argument('--checkpoint',required=True);q.add_argument('--cache');q.add_argument('--bootstrap',type=int)
    q=sub.add_parser('evaluate-workflow');q.add_argument('--stage1',required=True);q.add_argument('--stage2',required=True);q.add_argument('--cache',required=True);q.add_argument('--bootstrap',type=int)
    q=sub.add_parser('search');q.add_argument('--model',choices=['stage1','stage2','lstm','single_tft'],required=True)
    q.add_argument('--prefix',required=True);q.add_argument('--trials',type=int,default=10);q.add_argument('--cache')
    q=sub.add_parser('bundle');q.add_argument('--output',default='artifacts/sepsis_gpu_bundle.tar.gz')
    sub.add_parser('report')
    args=p.parse_args();c=load_config(args.config)
    if args.command=='probe':
        from .extract import probe;probe(c)
    elif args.command=='extract':
        from .extract import extract;extract(c,args.dry_run,args.cohort_only)
    elif args.command in ['prepare','preflight']:
        from . import prepare;getattr(prepare,args.command)(c)
    elif args.command=='pack':
        from .arrays import pack;pack(c)
    elif args.command=='train':
        from .train import train;train(c,args.model,args.run_id,args.cache,args.resume)
    elif args.command=='cache':
        from .train import cache_latents;cache_latents(c,args.checkpoint,args.output)
    elif args.command=='evaluate':
        from .evaluate import evaluate;print(evaluate(c,args.checkpoint,args.cache,args.bootstrap).to_string(index=False))
    elif args.command=='evaluate-workflow':
        from .evaluate import evaluate_workflow,transitions
        print(evaluate_workflow(c,args.stage1,args.stage2,args.cache,args.bootstrap).to_string(index=False))
        transitions(c,args.stage1,args.stage2,args.cache)
    elif args.command=='search':search(c,args)
    elif args.command=='bundle':bundle(c,args.config,args.output)
    elif args.command=='report':
        from .report import build_report;build_report(c)


def search(c,args):
    import random
    from .train import train
    rng=random.Random(c['seed']);seen=set();rows=[]
    space={'hidden_size':[32,64,128],'attention_heads':[2,4],
           'hidden_continuous_size':[16,32,64],'dropout':[.1,.2],'learning_rate':[.0005,.001]}
    if args.model in ['lstm','stage2']:
        space={k:space[k] for k in ['hidden_size','dropout','learning_rate']}
    capacity=1
    for values in space.values():capacity*=len(values)
    if args.trials<1 or args.trials>capacity:raise ValueError(f'trials must be in 1..{capacity}')
    for j in range(args.trials):
        while True:
            hp={k:rng.choice(v) for k,v in space.items()};key=tuple(hp.values())
            if key not in seen:seen.add(key);break
        trial=copy.deepcopy(c);trial['training'].update(hp)
        rid=f'{args.prefix}-{j:02d}'
        run=train(trial,args.model,rid,args.cache,resume=(Path(c['paths']['runs'])/rid/'run.json').exists())
        selection=json.loads((run/'selection.json').read_text())
        rows.append({'run_id':rid,'hyperparameters':hp,**selection})
        write_json(Path(c['paths']['runs'])/(args.prefix+'-search.json'),{'model':args.model,'seed':c['seed'],'trials':rows,'selected_run':min(rows,key=lambda z:z['validation_balanced_bce'])['run_id'],'selection_split':'validation'})


def bundle(c,config,output):
    root=Path(c['paths']['processed'])
    if not (root/'arrays'/'test'/'manifest.json').exists():raise ValueError('Run prepare and pack before bundling')
    dest=Path(output);dest.parent.mkdir(parents=True,exist_ok=True)
    # Explicit allowlist excludes raw data and the credential file.
    entries=[Path('src'),Path('pyproject.toml'),Path('README.md'),Path('scripts'),Path('notebooks'),Path('configs/local_environment.lock.txt'),Path('report/sepsis_rerun_checklist.yaml'),Path(config),root]
    if Path('configs/lightning_constraints.txt').exists():entries.append(Path('configs/lightning_constraints.txt'))
    if Path('vendor').exists():entries.append(Path('vendor'))
    reservation=c['cohort'].get('reservation')
    if reservation and Path(reservation['file']).exists():entries.append(Path(reservation['file']))
    entries+=list(Path('configs').glob('lookback_*bins.yaml'))
    entries += [p for p in [Path('report/sepsis_definition_review.md'),Path('report/sepsis_definition_audit'),Path('report/official_sepsis_table_check.json'),Path('report/lookback_review.md'),Path('report/precomputed_sepsis3_access_check.json'),Path('report/precomputed_definition_comparison.json'),Path('report/reserved_cohort_review.md'),Path('report/reserved_cohort_review.json'),Path('report/discharge_cutoff_review.md'),Path('report/discharge_cutoff_review.json'),Path('report/rerun_evidence.md'),Path('report/rerun_status.json'),Path('report/implementation_validation.json')] if p.exists()]
    with tarfile.open(dest,'w:gz',compresslevel=1) as archive:
        for item in entries:
            if item.is_absolute():raise ValueError('Bundle requires relative project paths')
            archive.add(item,arcname=str(item),filter=lambda t:None if '__pycache__' in t.name or '.egg-info' in t.name or 'credentials' in t.name.lower() else t)
    print('GPU bundle:',dest,'bytes:',dest.stat().st_size,flush=True)


if __name__=='__main__':main()
