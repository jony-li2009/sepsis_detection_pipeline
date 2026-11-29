#!/usr/bin/env python3
"""Train existing sepsis datasets on Apple MPS, CUDA or CPU; no new data extraction."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

# These must be set before importing torch.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO','0.8')
os.environ.setdefault('PYTORCH_MPS_LOW_WATERMARK_RATIO','0.6')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


class Tee:
    def __init__(self,terminal,log):self.terminal=terminal;self.log=log
    def write(self,text):self.terminal.write(text);self.log.write(text);self.flush()
    def flush(self):self.terminal.flush();self.log.flush()
    def isatty(self):return self.terminal.isatty()


def check_device(c,prefix):
    """Real-data forward/backward and balanced-validation checks; no saved model."""
    import numpy as np
    import torch
    from sepsis_rerun.common import LABS,write_json
    from sepsis_rerun.models import LabRefinement,masked_weighted_bce
    from sepsis_rerun.train import Windows,collate,device_for,make_model,validation_score,class_counts,set_seed,loss_validity
    set_seed(c['seed']);device=device_for(c)
    base=Windows(c['paths']['processed'],'train','stage1')
    # Include observed positive and negative labels at every horizon.
    positives=[np.flatnonzero((base.y[:,j]==1)&base.valid[:,j])[:8] for j in range(base.y.shape[1])]
    negative=np.flatnonzero((base.y[:,-1]==0)&base.valid.all(axis=1))
    if any(not len(p) for p in positives) or not len(negative):raise ValueError('Device check requires both classes')
    indices=np.unique(np.r_[np.concatenate(positives),negative[:8]])
    result={'purpose':'Device verification only; no scientific training/checkpoint','device':str(device),
            'dataset_id':base.info['dataset_id'],'lookback_bins':base.maximum,'models':{}}
    stage1=None;latent=None
    for kind in ['stage1','single_tft','lstm']:
        data=Windows(c['paths']['processed'],'train',kind)
        batch=collate([data[int(j)] for j in indices]);x,cat,lengths,y,_=batch
        model=make_model(kind,data.info,c['training']).to(device)
        logits,z=model(x.to(device),cat.to(device),lengths.to(device))
        pos,neg=class_counts(data)
        valid=torch.from_numpy(loss_validity(data,indices)).to(device)
        loss=masked_weighted_bce(logits,y.to(device),valid,torch.tensor(neg/pos,dtype=torch.float32,device=device))
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        torch.optim.Adam(model.parameters(),lr=c['training']['learning_rate']).step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        # Original dataset indices drive the horizon eligibility lookup.
        score=validation_score(model,[batch],kind,device,data.valid,data.sample_weights)
        assert np.isfinite(score)
        result['models'][kind]={'rows':len(indices),'forward_backward_optimizer':'passed','balanced_validation_bce':score}
        if kind=='stage1':stage1=model
        print(kind,'device check passed',flush=True)
    stage1.eval();stage1.zero_grad(set_to_none=True)
    for p in stage1.parameters():p.requires_grad_(False)
    x,cat,lengths,y,_=collate([base[int(j)] for j in indices])
    with torch.no_grad():_,latent=stage1(x.to(device),cat.to(device),lengths.to(device))
    feature_count=base.info['vital_feature_count']
    labdata=Windows(c['paths']['processed'],'train','single_tft')
    labs=torch.tensor(np.stack([labdata[int(j)][0][-1,feature_count:] for j in indices]),device=device)
    stage2=LabRefinement(latent.shape[1],2*len(LABS),y.shape[1],c['training']).to(device)
    logits=stage2(latent,labs)
    loss=masked_weighted_bce(logits,y.to(device),torch.tensor(np.array(base.valid[indices]),device=device))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in stage1.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in stage2.parameters())
    torch.optim.Adam(stage2.parameters(),lr=c['training']['learning_rate']).step()
    assert all(torch.isfinite(p).all() for p in stage2.parameters())
    result['models']['stage2']={'forward_backward_optimizer':'passed','stage1_frozen':True}
    write_json(f'artifacts/{prefix}_device_check.json',result)
    print('All four model paths passed on',device,flush=True)


def run_history(args,hours):
    session_started=time.perf_counter()
    import torch
    import yaml
    from sepsis_rerun.common import load_config,write_json
    from sepsis_rerun.train import train,cache_latents,device_for
    from sepsis_rerun.cli import search
    source=args.config or ('configs/rerun.yaml' if hours==6 else 'configs/lookback_6bins.yaml')
    c=load_config(source);prefix=f'{args.prefix}{hours}h'
    if c['features']['max_encoder_length'] * c['features']['bin_minutes'] != hours * 60:
        raise ValueError('Configuration lookback differs from --lookback')
    if args.sampling=='onset_anchored':
        from sepsis_rerun.anchor_dataset import configure_anchors
        c,suffix=configure_anchors(c);prefix+=suffix
    elif args.sampling=='lead_time':
        from sepsis_rerun.lead_time import configure_lead_time
        c,suffix=configure_lead_time(c);prefix+=suffix
    if args.horizons is not None:
        from sepsis_rerun.horizons import configure_horizons
        c,suffix=configure_horizons(c,args.horizons);prefix+=suffix
    c['training'].update(accelerator=args.device,batch_size=args.batch_size,epochs=args.epochs,
                         log_every_steps=100)
    if args.negative_sampling!='all_windows':c['training']['negative_sampling']=args.negative_sampling
    root=Path(c['paths']['processed'])
    if json.loads((root/'preflight.json').read_text())['status']!='passed':raise ValueError('Data preflight must pass')
    for split in (['train','validation'] if args.horizons is not None or args.sampling in ['onset_anchored','lead_time'] else ['train','validation','test']):
        if not (root/'arrays'/split/'manifest.json').is_file():raise ValueError('Packed data missing: '+split)
    device=device_for(c)
    print(f'Lookback: {hours} hours; device: {device}; batch size: {args.batch_size}; epochs: {args.epochs}',flush=True)
    print('Small real-data device verification.' if args.check else 'Negative sampling: '+args.negative_sampling+'. Selection and thresholds use validation only.',flush=True)
    if device.type=='cpu':print('CPU selected; full-cohort training may take substantially longer.',flush=True)
    if args.check:
        check_device(c,prefix)
        return
    config_path=Path('artifacts/local_configs')/(prefix+'.yaml')
    config_path.parent.mkdir(parents=True,exist_ok=True)
    if config_path.exists() and yaml.safe_load(config_path.read_text())!=c:
        raise ValueError('Local settings changed; choose a new --prefix to keep previous runs separate')
    config_path.write_text(yaml.safe_dump(c,sort_keys=False))
    selected={};cache=Path('artifacts')/(prefix+'-stage1_cache')
    for kind in args.models:
        if kind=='stage2':
            selection=Path(c['paths']['runs'])/(prefix+'-stage1-search.json')
            if not selection.exists():raise ValueError('Train Stage 1 first using this prefix')
            stage1=json.loads(selection.read_text())['selected_run']
            cache_latents(c,Path(c['paths']['runs'])/stage1/'best.pt',cache)
        search_prefix=prefix+'-'+kind
        if args.trials==1:
            run_id=search_prefix+'-main'
            path=Path(c['paths']['runs'])/run_id
            remaining=None if args.session_hours is None else max(0.,args.session_hours*3600-(time.perf_counter()-session_started))
            run=train(c,kind,run_id,cache if kind=='stage2' else None,resume=(path/'run.json').exists(),time_limit_seconds=remaining)
            if not ((run/'selection.json').exists() and (run/'thresholds.json').exists()):
                print('Partial training session saved; do not start Stage 2 until Stage 1 selection completes.',flush=True)
                return
            selection=json.loads((run/'selection.json').read_text())
            write_json(Path(c['paths']['runs'])/(search_prefix+'-search.json'),
                       {'model':kind,'seed':c['seed'],'selection_split':'validation','selected_run':run_id,
                        'trials':[{'run_id':run_id,'hyperparameters':c['training'],**selection}],
                        'scope':'One fixed configuration; full hyperparameter search remains optional'})
        else:
            search(c,SimpleNamespace(model=kind,prefix=search_prefix,trials=args.trials,cache=str(cache) if kind=='stage2' else None))
        selected[kind]=json.loads((Path(c['paths']['runs'])/(search_prefix+'-search.json')).read_text())['selected_run']
        if device.type=='mps':torch.mps.empty_cache()
    write_json(f'artifacts/{prefix}_local_training.json',{'config':str(config_path),'selected_runs':selected,
        'device':str(device),'lookback_hours':hours,'trials_per_model':args.trials,
        'test_evaluation':'Deferred until lookback and models are locked using validation'})
    print('Training complete for',prefix,'; selected runs:',selected,flush=True)
    print('Test evaluation remains deferred. Rerun this command to resume from the last completed epoch.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lookback',choices=['6','3','both'],default='6')
    parser.add_argument('--config',help='Explicit rolling-source configuration; use with one lookback')
    parser.add_argument('--horizons',type=int,nargs='+',help='Train Stage 1 on selected existing forecast hours, e.g. --horizons 1')
    parser.add_argument('--sampling',choices=['rolling','onset_anchored','lead_time'],default='rolling')
    parser.add_argument('--negative-sampling',choices=['all_windows','per_stay_head'],default='all_windows')
    parser.add_argument('--device',choices=['auto','mps','cuda','cpu'],default='auto')
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--trials',type=int,default=1)
    parser.add_argument('--session-hours',type=float,help='Single-configuration session budget, checked between epochs; does not change total epochs')
    parser.add_argument('--prefix',default='mac')
    parser.add_argument('--models',nargs='+',choices=['stage1','stage2','lstm','single_tft'],default=['stage1','stage2','lstm','single_tft'])
    parser.add_argument('--check',action='store_true',help='Check all four device paths on real data without fitting a publication model')
    args=parser.parse_args()
    if args.negative_sampling=='per_stay_head' and args.sampling!='lead_time':parser.error('Per-stay/head sampling requires --sampling lead_time')
    if args.config and args.lookback=='both':parser.error('--config requires one lookback')
    if min(args.batch_size,args.epochs,args.threads,args.trials)<1:parser.error('Numeric settings must be positive')
    if args.session_hours is not None and (not 0<args.session_hours<1000 or args.trials!=1):parser.error('--session-hours requires a positive finite budget and --trials 1')
    if not args.prefix or any(x in args.prefix for x in ['/', '\\','..']):parser.error('Prefix must be a simple run name')
    if len(set(args.models))!=len(args.models):parser.error('Do not repeat models')
    if args.horizons is not None and args.models!=['stage1']:parser.error('--horizons currently requires --models stage1')
    if args.sampling=='onset_anchored' and args.models!=['stage1']:parser.error('Onset-anchored runner currently requires --models stage1')
    args.models=[m for m in ['stage1','stage2','lstm','single_tft'] if m in args.models]
    os.chdir(Path(__file__).resolve().parents[1])
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(args.threads,2))
    sleeper=None
    if sys.platform=='darwin':
        sleeper=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())])
    try:
        for hours in ([6,3] if args.lookback=='both' else [int(args.lookback)]):
            log_path=Path('artifacts/training_logs')/f'{args.prefix}{hours}h_local.log'
            log_path.parent.mkdir(parents=True,exist_ok=True)
            stdout,stderr=sys.stdout,sys.stderr
            with log_path.open('a',buffering=1) as log:
                sys.stdout=Tee(stdout,log);sys.stderr=Tee(stderr,log)
                try:run_history(args,hours)
                finally:sys.stdout=stdout;sys.stderr=stderr
    finally:
        if sleeper is not None:sleeper.terminate();sleeper.wait()


if __name__=='__main__':main()
