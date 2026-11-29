#!/usr/bin/env python3
"""Launch with torchrun: batch size is the global total, workers are per rank."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def check(c,device,prefix):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from sepsis_rerun.common import write_json,LABS
    from sepsis_rerun.train import Windows,make_model,class_counts,collate
    from sepsis_rerun.models import LabRefinement
    from sepsis_rerun.distributed import Head,loader,inputs,global_loss,score
    rank=dist.get_rank();world=dist.get_world_size();results={};stage1=None
    base=Windows(c['paths']['processed'],'train','stage1')
    positive=[np.flatnonzero((base.y[:,j]==1)&base.valid[:,j])[:8] for j in range(base.y.shape[1])]
    negative=np.flatnonzero((base.y[:,-1]==0)&base.valid.all(1))[:8]
    if any(len(p)<8 for p in positive) or len(negative)<8:raise ValueError('Check requires positive and negative real-data rows')
    idx=np.unique(np.r_[np.concatenate(positive),negative])
    for kind in ['stage1','single_tft','lstm']:
        ds=Windows(c['paths']['processed'],'train',kind)
        raw=make_model(kind,ds.info,c['training']).to(device)
        head=Head(raw,kind);model=DistributedDataParallel(head,device_ids=[device.index] if device.type=='cuda' else None,find_unused_parameters=True)
        data,_=loader(ds,idx,c,kind,rank,world,False)
        pos,neg=class_counts(ds);weights=torch.tensor(neg/pos,dtype=torch.float32,device=device)
        for batch,valid in data:
            args,y=inputs(batch,kind,device)
            loss,_=global_loss(model(*args),y,valid.to(device),weights);loss.backward()
            assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in raw.parameters())
            torch.optim.Adam(raw.parameters(),lr=c['training']['learning_rate']).step()
        value=score(head,data,kind,device)
        assert np.isfinite(value)
        results[kind]={'distributed_forward_backward_optimizer':'passed','validation_balanced_bce':value}
        if kind=='stage1':stage1=raw
        if rank==0:print(kind,'DDP check passed',flush=True)
        del model
    # Frozen Stage 1 and lab refinement, using different real rows on each rank.
    stage1.eval();stage1.zero_grad(set_to_none=True)
    for p in stage1.parameters():p.requires_grad_(False)
    batch=collate([base[int(j)] for j in idx[rank::world]])
    x,cat,lengths,y,rows=batch
    with torch.no_grad():_,latent=stage1(x.to(device),cat.to(device),lengths.to(device))
    labdata=Windows(c['paths']['processed'],'train','single_tft')
    labs=torch.tensor(np.stack([labdata[int(j)][0][-1,base.info['vital_feature_count']:] for j in rows.numpy()]),device=device)
    raw=LabRefinement(latent.shape[1],2*len(LABS),y.shape[1],c['training']).to(device)
    model=DistributedDataParallel(Head(raw,'stage2'),device_ids=[device.index] if device.type=='cuda' else None)
    loss,_=global_loss(model(latent,labs),y.to(device),torch.tensor(np.array(base.valid[rows.numpy()]),device=device),None)
    loss.backward();assert torch.isfinite(loss) and all(p.grad is None for p in stage1.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in raw.parameters())
    torch.optim.Adam(raw.parameters(),lr=c['training']['learning_rate']).step()
    results['stage2']={'distributed_forward_backward_optimizer':'passed','stage1_frozen':True}
    if rank==0:
        write_json(f'artifacts/{prefix}_ddp_device_check.json',{'purpose':'Device verification only; no scientific checkpoint','world_size':world,'dataset_id':base.info['dataset_id'],'models':results})
        print('All four model paths passed with DDP on',world,'GPUs',flush=True)
    dist.barrier()


def benchmark(c,device,prefix,kind,steps,warmup):
    """Measure full-size real batches; temporary model updates are discarded."""
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from sepsis_rerun.common import write_json
    from sepsis_rerun.train import Windows,make_model,class_counts
    from sepsis_rerun.distributed import Head,loader,inputs,global_loss
    from sepsis_rerun.sampling import training_plan
    if kind=='stage2':raise ValueError('Benchmark Stage 1 or a baseline; Stage 2 requires its frozen cache')
    rank=dist.get_rank();world=dist.get_world_size()
    ds=Windows(c['paths']['processed'],'train',kind)
    rows=np.flatnonzero(ds.valid.any(1))
    sampler_plan=training_plan(ds,c)
    selected=sampler_plan.epoch(0) if sampler_plan is not None else None
    data,_=loader(ds,rows,c,kind,rank,world,True,selected)
    if len(data)<steps+warmup:raise ValueError('Not enough full benchmark steps')
    raw=make_model(kind,ds.info,c['training']).to(device)
    model=DistributedDataParallel(Head(raw,kind),device_ids=[device.index],find_unused_parameters=True)
    optimizer=torch.optim.Adam(raw.parameters(),lr=c['training']['learning_rate'])
    pos,neg=class_counts(ds)
    if sampler_plan is not None:neg=sampler_plan.negative_counts
    weights=torch.tensor(neg/pos,dtype=torch.float32,device=device)
    iterator=iter(data)
    for step in range(warmup+steps):
        if step==warmup:
            dist.barrier();torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device);started=time.perf_counter()
        batch,valid=next(iterator);args,y=inputs(batch,kind,device)
        loss,_=global_loss(model(*args),y,valid.to(device,non_blocking=True),weights)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(raw.parameters(),1.);optimizer.step()
    torch.cuda.synchronize(device)
    elapsed=torch.tensor(time.perf_counter()-started,device=device,dtype=torch.float64)
    dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
    memory=[None]*world;dist.all_gather_object(memory,torch.cuda.max_memory_allocated(device))
    available=len(selected) if selected is not None else len(rows)
    seconds=float(elapsed);samples=min(available,c['training']['batch_size']*(warmup+steps))-min(available,c['training']['batch_size']*warmup)
    result={'purpose':'Throughput benchmark; temporary model updates discarded; training rows only',
            'model':kind,'world_size':world,'global_batch_size':c['training']['batch_size'],
            'workers_per_rank':c['training']['num_workers'],'measured_steps':steps,'warmup_steps':warmup,
            'seconds':seconds,'seconds_per_step':seconds/steps,'windows_per_second':samples/seconds,
            'peak_allocated_bytes_per_gpu':memory,'dataset_id':ds.info['dataset_id'],
            'negative_sampling':c['training'].get('negative_sampling','all_windows')}
    if rank==0:
        name=f'artifacts/{prefix}_{kind}_b{c["training"]["batch_size"]}_w{c["training"]["num_workers"]}_benchmark.json'
        write_json(name,result);print(json.dumps(result,indent=2),flush=True)
    dist.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lookback',type=int,choices=[6,3],default=6)
    parser.add_argument('--config',help='Explicit rolling-source configuration')
    parser.add_argument('--horizons',type=int,nargs='+',help='Train Stage 1 on selected existing forecast hours, e.g. --horizons 1')
    parser.add_argument('--sampling',choices=['rolling','onset_anchored','lead_time'],default='rolling')
    parser.add_argument('--negative-sampling',choices=['all_windows','per_stay_head'],default='all_windows')
    parser.add_argument('--batch-size',type=int,default=512,help='Global total across GPUs')
    parser.add_argument('--workers',type=int,default=2,help='Data-loader workers per GPU process')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--session-hours',type=float,default=10)
    parser.add_argument('--prefix',default='kgddp')
    parser.add_argument('--models',nargs='+',choices=['stage1','stage2','lstm','single_tft'],default=['stage1'])
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--no-early-stop',action='store_true',help='Train all configured epochs; session budget still pauses safely')
    parser.add_argument('--benchmark-steps',type=int,default=0,help='Temporary real-batch throughput check; saves no model')
    parser.add_argument('--warmup-steps',type=int,default=3)
    args=parser.parse_args()
    if args.batch_size<1 or args.workers<0 or args.threads<1 or args.epochs<1 or not 0<args.session_hours<1000:parser.error('Invalid numeric settings')
    if args.benchmark_steps<0 or args.warmup_steps<0 or (args.check and args.benchmark_steps):parser.error('Choose a check or a benchmark')
    if args.benchmark_steps and len(args.models)!=1:parser.error('Benchmark one model at a time')
    if not args.prefix or any(s in args.prefix for s in ['/','\\','..']):parser.error('Use a simple prefix')
    if len(set(args.models))!=len(args.models):parser.error('Repeated models')
    if args.horizons is not None and args.models!=['stage1']:parser.error('--horizons currently requires --models stage1')
    if args.sampling=='onset_anchored' and args.models!=['stage1']:parser.error('Onset-anchored runner currently requires --models stage1')
    if args.negative_sampling=='per_stay_head' and args.sampling!='lead_time':parser.error('Per-stay/head sampling requires --sampling lead_time')
    os.chdir(Path(__file__).resolve().parents[1])
    import torch
    import torch.distributed as dist
    from sepsis_rerun.common import load_config,write_json
    from sepsis_rerun.train import set_seed,cache_latents
    from sepsis_rerun.distributed import train
    if not torch.cuda.is_available():raise ValueError('DDP runner requires CUDA')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    dist.init_process_group('nccl',timeout=timedelta(hours=12))
    try:
        device=torch.device('cuda',rank);world=dist.get_world_size()
        if world<2:raise ValueError('Use torchrun --nproc_per_node=2')
        if args.batch_size<world:raise ValueError('Global batch must be at least the GPU count')
        c=load_config(args.config or ('configs/rerun.yaml' if args.lookback==6 else 'configs/lookback_6bins.yaml'))
        if c['features']['max_encoder_length'] * c['features']['bin_minutes'] != args.lookback * 60:
            raise ValueError('Configuration lookback differs from --lookback')
        c['training'].update(accelerator='cuda',batch_size=args.batch_size,epochs=args.epochs,
                             num_workers=args.workers,distributed_world_size=world,strategy='ddp')
        if args.negative_sampling!='all_windows':c['training']['negative_sampling']=args.negative_sampling
        prefix=f'{args.prefix}{args.lookback}h'
        if args.sampling=='onset_anchored':
            from sepsis_rerun.anchor_dataset import configure_anchors
            failure=[None]
            if dist.get_rank()==0:
                try:configure_anchors(c)
                except Exception as exc:failure[0]=str(exc)
            dist.broadcast_object_list(failure,src=0)
            if failure[0] is not None:raise ValueError('Exact-anchor preparation failed: '+failure[0])
            c,suffix=configure_anchors(c,prepare=False);prefix+=suffix
        elif args.sampling=='lead_time':
            from sepsis_rerun.lead_time import configure_lead_time
            failure=[None]
            if dist.get_rank()==0:
                try:configure_lead_time(c)
                except Exception as exc:failure[0]=str(exc)
            dist.broadcast_object_list(failure,src=0)
            if failure[0] is not None:raise ValueError('Lead-time preparation failed: '+failure[0])
            c,suffix=configure_lead_time(c,prepare_data=False);prefix+=suffix
        if args.horizons is not None:
            from sepsis_rerun.horizons import configure_horizons
            failure=[None]
            if dist.get_rank()==0:
                try:configure_horizons(c,args.horizons)
                except Exception as exc:failure[0]=str(exc)
            dist.broadcast_object_list(failure,src=0)
            if failure[0] is not None:raise ValueError('Horizon preparation failed: '+failure[0])
            c,suffix=configure_horizons(c,args.horizons,prepare=False)
            prefix+=suffix
        root=Path(c['paths']['processed'])
        if json.loads((root/'preflight.json').read_text())['status']!='passed':raise ValueError('Data preflight failed')
        set_seed(c['seed'])
        if args.check:
            check(c,device,prefix);return
        if args.benchmark_steps:
            benchmark(c,device,prefix,args.models[0],args.benchmark_steps,args.warmup_steps);return
        log=None
        if dist.get_rank()==0:
            from train_local import Tee
            p=Path('artifacts/training_logs')/(prefix+'_ddp.log');p.parent.mkdir(parents=True,exist_ok=True)
            log=p.open('a',buffering=1);sys.stdout=Tee(sys.stdout,log);sys.stderr=Tee(sys.stderr,log)
        session=time.perf_counter();selected={}
        for kind in [m for m in ['stage1','stage2','lstm','single_tft'] if m in args.models]:
            # A stable per-model seed and per-rank dropout stream; resume restores all ranks.
            set_seed(c['seed'])
            cache=None
            if kind=='stage2':
                path=Path(c['paths']['runs'])/(prefix+'-stage1-search.json')
                if not path.exists():raise ValueError('Complete DDP Stage 1 first')
                checkpoint=Path(c['paths']['runs'])/json.loads(path.read_text())['selected_run']/'best.pt'
                cache=Path('artifacts')/(prefix+'-stage1_cache')
                if dist.get_rank()==0:cache_latents(c,checkpoint,cache)
                dist.barrier()
            run_id=prefix+'-'+kind+'-main'
            remaining=max(0.,args.session_hours*3600-(time.perf_counter()-session))
            run=train(c,kind,run_id,device,cache,remaining,early_stopping=not args.no_early_stop)
            if not ((run/'selection.json').exists() and (run/'thresholds.json').exists()):return
            selected[kind]=run_id
            if dist.get_rank()==0:
                selection=json.loads((run/'selection.json').read_text())
                write_json(Path(c['paths']['runs'])/(prefix+'-'+kind+'-search.json'),{'model':kind,'selected_run':run_id,'selection_split':'validation','scope':'One fixed DDP configuration','trials':[{'run_id':run_id,**selection}]})
            dist.barrier()
        if dist.get_rank()==0:
            write_json(f'artifacts/{prefix}_ddp_training.json',{'selected_runs':selected,'world_size':world,'global_batch_size':args.batch_size,'workers_per_rank':args.workers,'test_evaluation':'Deferred until validation selection is locked'})
            print('DDP training complete; test evaluation deferred.',flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':main()
