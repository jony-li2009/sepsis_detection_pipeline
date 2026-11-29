"""DDP training with exact global batches and horizon-wise global loss reduction."""
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset, DataLoader
from .common import digest, file_hash, write_json
from .models import LabRefinement
from .sampling import training_plan, plan_hash, head_mask
from .train import (Windows, Events, collate, class_counts, make_model, load_checkpoint,
                    save_checkpoint, restore_rng_state, predict, set_seed, loss_validity)


class GlobalBatches:
    """Partition each global batch without duplicating or discarding real rows."""
    def __init__(self,n,batch_size,rank,world_size,seed,shuffle=True):
        self.n=n;self.batch_size=batch_size;self.rank=rank;self.world_size=world_size
        self.seed=seed;self.shuffle=shuffle;self.epoch=0
        self.plan=None
    def set_plan(self,plan):
        self.plan=plan;self.n=len(plan)
    def __len__(self):return math.ceil(self.n/self.batch_size)
    def __iter__(self):
        indices=torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist() if self.shuffle else list(range(self.n))
        for start in range(0,self.n,self.batch_size):
            batch=indices[start:start+self.batch_size]
            a=len(batch)*self.rank//self.world_size;b=len(batch)*(self.rank+1)//self.world_size
            # A zero-validity dummy maintains DDP participation for a tiny final batch.
            selected=batch[a:b]
            if self.plan is not None:selected=[tuple(int(v) for v in self.plan[i]) for i in selected]
            yield selected if a<b else [-1]


class Rows(Dataset):
    def __init__(self,dataset,indices):self.dataset=dataset;self.indices=indices
    def __len__(self):return len(self.indices)
    def __getstate__(self):
        # NumPy memmaps otherwise serialize their contents into each spawned worker.
        ds=self.dataset
        reopen=('events',str(ds.root),str(ds.cache.parent),ds.cache.name) if isinstance(ds,Events) else ('windows',str(ds.root.parent.parent),ds.root.name,ds.kind)
        return {'indices':self.indices,'reopen':reopen}
    def __setstate__(self,state):
        mode,*args=state['reopen']
        self.dataset=Events(*args) if mode=='events' else Windows(*args)
        self.indices=state['indices']
    def __getitem__(self,i):
        if isinstance(i,tuple):
            j,bits=i
            valid=loss_validity(self.dataset,j)*head_mask(bits,self.dataset.y.shape[1])
            return self.dataset[j],valid
        j=int(self.indices[max(i,0)])
        valid=loss_validity(self.dataset,j) if i>=0 else np.zeros(self.dataset.y.shape[1],dtype='float32')
        return self.dataset[j],valid


class Collator:
    def __init__(self,kind):self.kind=kind
    def __call__(self,rows):
        batch=torch.utils.data.default_collate([r[0] for r in rows]) if self.kind=='stage2' else collate([r[0] for r in rows])
        return batch,torch.from_numpy(np.stack([r[1] for r in rows]))


class Head(nn.Module):
    """Expose only the loss output to DDP's unused-parameter detection."""
    def __init__(self,model,kind):super().__init__();self.model=model;self.kind=kind
    def forward(self,*inputs):
        result=self.model(*inputs)
        return result if self.kind=='stage2' else result[0]


def inputs(batch,kind,device):
    count=2 if kind=='stage2' else 3
    return [x.to(device,non_blocking=True) for x in batch[:count]],batch[-2].to(device,non_blocking=True)


def global_loss(logits,y,valid,weights):
    """DDP averages gradients; scale local numerators to the exact global masked BCE."""
    loss=F.binary_cross_entropy_with_logits(logits,y,pos_weight=weights,reduction='none')
    valid=valid.to(loss.dtype);counts=valid.sum(0)
    dist.all_reduce(counts)
    active=counts>0
    numerator=(loss*valid).sum(0)
    if not active.any():return loss.sum()*0,loss.new_zeros(())
    local=(numerator[active]/counts[active]).mean()
    value=local.detach().clone();dist.all_reduce(value)
    return local*dist.get_world_size(),value


@torch.no_grad()
def score(head,loader,kind,device):
    head.eval();totals=None
    for batch,valid in loader:
        args,y=inputs(batch,kind,device);logits=head(*args)
        loss=F.binary_cross_entropy_with_logits(logits,y,reduction='none').double()
        v=valid.to(device);y=y.double()
        parts=torch.stack([(y*v).sum(0),((1-y)*v).sum(0),(loss*y*v).sum(0),(loss*(1-y)*v).sum(0)])
        totals=parts if totals is None else totals+parts
    if totals is None:raise ValueError('Empty validation dataset')
    dist.all_reduce(totals)
    p,n,lp,ln=totals
    if ((p==0)|(n==0)).any():raise ValueError('Degenerate validation horizon')
    return float(((lp/p+ln/n)/2).mean().cpu())


def rng():
    return {'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'mps_rng':None}


def loader(dataset,indices,c,kind,rank,world,shuffle,plan=None):
    batches=GlobalBatches(len(indices),c['training']['batch_size'],rank,world,c['seed'],shuffle)
    if plan is not None:batches.set_plan(plan)
    workers=c['training'].get('num_workers',0)
    options={'num_workers':workers,'pin_memory':c['training']['accelerator']=='cuda',
             'generator':torch.Generator().manual_seed(c['seed']+rank+(0 if shuffle else 100000))}
    if workers:options.update(persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn')
    return DataLoader(Rows(dataset,indices),batch_sampler=batches,collate_fn=Collator(kind),**options),batches


def train(c,kind,run_id,device,cache=None,time_limit_seconds=None,early_stopping=True):
    started_session=time.perf_counter();rank=dist.get_rank();world=dist.get_world_size()
    root=Path(c['paths']['processed']);run=Path(c['paths']['runs'])/run_id
    ds_id=json.loads((root/'manifest.json').read_text())['dataset_id']
    ci=None
    if kind=='stage2':
        ci=json.loads((Path(cache)/'manifest.json').read_text())
        if ci['dataset_id']!=ds_id:raise ValueError('Cache belongs to another dataset')
        tr,va=Events(root,cache,'train'),Events(root,cache,'validation')
        info={'latent_size':ci['latent_size'],'horizons':c['features']['horizons_hours']}
        model=LabRefinement(ci['latent_size'],12,len(info['horizons']),c['training'])
    else:
        tr,va=Windows(root,'train',kind),Windows(root,'validation',kind)
        info=tr.info;model=make_model(kind,info,c['training'])
    trrows=np.flatnonzero(tr.valid.any(1));varows=np.flatnonzero(va.valid.any(1))
    pos,neg=class_counts(tr);vp,vn=class_counts(va)
    negative_plan=training_plan(tr,c)
    if negative_plan is not None:neg=negative_plan.negative_counts
    if ((pos==0)|(neg==0)|(vp==0)|(vn==0)).any():raise ValueError('Every horizon requires both classes')
    metadata={'kind':kind,'dataset_id':ds_id,'split_id':json.loads((root/'manifest.json').read_text())['split_id'],
              'seed':c['seed'],'hyperparameters':c['training'],'info':info,'config':c,
              'cache':str(cache) if cache else None,'cache_id':digest(ci) if ci else None,
              'pos_weight':(neg/pos).tolist(),'criterion':'validation balanced BCE, unweighted per class and horizon',
              'train_windows':len(trrows),'validation_windows':len(varows),
              'distributed_world_size':world,'batch_size_semantics':'global total across all ranks'}
    if tr.sample_weights is not None:
        metadata.update(criterion='validation balanced BCE with per-stay positive weighting and per-window negative weighting',
                        sample_weighting='inverse eligible positive windows per stay/head; negative windows weight one')
    if negative_plan is not None:
        metadata.update(negative_sampling=negative_plan.metadata(),
                        train_candidate_windows=len(trrows),train_windows='varies by epoch after selected-head union',
                        sample_weighting='positive inverse windows per stay/head; one sampled negative window per stay/head',
                        effective_training_positive=pos.tolist(),effective_training_negative=neg.tolist())
    if rank==0:run.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    model.to(device);head=Head(model,kind)
    ddp=DistributedDataParallel(head,device_ids=[device.index] if device.type=='cuda' else None,find_unused_parameters=True)
    set_seed(c['seed']+rank)
    optimizer=torch.optim.Adam(model.parameters(),lr=c['training']['learning_rate'])
    epoch0=0;best=float('inf');best_epoch=-1
    # Rank 0 can create run.json before a slower rank checks it. All ranks must
    # take the same fresh-run/resume branch or their collectives can deadlock.
    existing=torch.tensor(int(rank==0 and (run/'run.json').exists()),dtype=torch.int64,device=device)
    dist.broadcast(existing,0)
    if existing.item():
        if digest(json.loads((run/'run.json').read_text()))!=digest(metadata):raise ValueError('DDP run settings changed; use a new prefix')
        decision=torch.zeros((),dtype=torch.int64,device=device)
        if rank==0 and (run/'selection.json').exists() and (run/'thresholds.json').exists():
            extend=not early_stopping and (run/'last.pt').exists() and load_checkpoint(run/'last.pt','cpu')['epoch']+1<c['training']['epochs']
            decision.fill_(2 if extend else 1)
        dist.broadcast(decision,0)
        if decision.item()==1:return run
        if decision.item()==2:
            if rank==0:
                (run/'selection.json').unlink();(run/'thresholds.json').unlink()
                search=run.parent/(run_id.removesuffix('-main')+'-search.json')
                if search.exists() and json.loads(search.read_text()).get('selected_run')==run_id:search.unlink()
                write_json(run/'session_progress.json',{'status':'partial','selection_finalized':False,'reason':'Continue early-stopped run to fixed epoch limit'})
            dist.barrier()
        if (run/'last.pt').exists():
            state=load_checkpoint(run/'last.pt',device);model.load_state_dict(state['state_dict']);optimizer.load_state_dict(state['optimizer'])
            epoch0=state['epoch']+1;best=state['best_score'];best_epoch=state['best_epoch']
            restore_rng_state(state['rng_by_rank'][rank],device)
    elif rank==0:
        write_json(run/'run.json',metadata)
        (run/'config.yaml').write_text(__import__('yaml').safe_dump(c))
        import subprocess,sys
        (run/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    dist.barrier()
    if rank==0:
        with (run/'stopping_policy.jsonl').open('a') as f:
            f.write(json.dumps({'resume_epoch':epoch0,'early_stopping':early_stopping,
                                'total_epochs':c['training']['epochs'],'patience':c['training']['patience'] if early_stopping else None,
                                'session_started_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()})+'\n')
    trainloader,sampler=loader(tr,trrows,c,kind,rank,world,True,
                               negative_plan.epoch(epoch0) if negative_plan is not None else None)
    valloader,_=loader(va,varows,c,kind,rank,world,False)
    weights=torch.tensor(neg/pos,dtype=torch.float32,device=device)
    previous=0.
    if (run/'epochs.jsonl').exists():
        records=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()]
        if records:previous=records[-1]['seconds']
    stop=c['training']['epochs'] if not early_stopping or epoch0==0 or epoch0-1-best_epoch<c['training']['patience'] else epoch0
    completed_epochs=epoch0
    if rank==0:print(f'DDP {kind}: {world} ranks; global batch {c["training"]["batch_size"]}; {len(trainloader)} steps/epoch; {c["training"].get("num_workers",0)} workers/rank',flush=True)
    for epoch in range(epoch0,stop):
        elapsed=time.perf_counter()-started_session
        pause=torch.tensor(int(rank==0 and time_limit_seconds is not None and (elapsed>=time_limit_seconds or (previous and elapsed+previous>time_limit_seconds))),device=device)
        dist.broadcast(pause,0)
        if pause.item():
            if rank==0:
                write_json(run/'session_progress.json',{'status':'partial','completed_epochs':epoch,'selection_finalized':False,'reason':'DDP session budget'})
                print('DDP session paused; completed checkpoints saved. Repeat this configuration to resume.',flush=True)
            dist.barrier();return run
        sampling_record={}
        epoch_rows=len(trrows)
        if negative_plan is not None:
            plan=negative_plan.epoch(epoch);sampler.set_plan(plan);epoch_rows=len(plan)
            fingerprints=[None]*world;dist.all_gather_object(fingerprints,plan_hash(plan))
            if len(set(fingerprints))!=1:raise ValueError('Ranks disagree on the sampled epoch')
            sampling_record={'negative_sampling':'per_stay_head','sampling_plan_sha256':fingerprints[0],
                             'sampled_input_windows':epoch_rows,'negative_targets':neg.astype(int).tolist()}
        sampler.epoch=epoch;ddp.train();total=0.;n=0;started=time.perf_counter()
        for step,(batch,valid) in enumerate(trainloader,1):
            args,y=inputs(batch,kind,device);logits=ddp(*args)
            loss,value=global_loss(logits,y,valid.to(device,non_blocking=True),weights)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            count=min(c['training']['batch_size'],epoch_rows-(step-1)*c['training']['batch_size'])
            total+=float(value)*count;n+=count
            if rank==0 and (step%100==0 or step==len(trainloader)):
                print(f'epoch {epoch+1} step {step}/{len(trainloader)}: train BCE={total/n:.6f}; elapsed={(time.perf_counter()-started)/60:.1f} min',flush=True)
        value=score(head,valloader,kind,device)
        if value<best:best=value;best_epoch=epoch
        states=[None]*world;dist.all_gather_object(states,rng())
        if rank==0:
            state={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'best_score':best,'best_epoch':best_epoch,
                   'metadata':metadata,'validation_balanced_bce':value,'training_weighted_bce':total/n,'rng_by_rank':states,
                   'early_stopping':early_stopping,'sampling':sampling_record,**states[0]}
            name=f'epoch_{epoch+1:03d}.pt';save_checkpoint(state,run/name)
            if best_epoch==epoch:save_checkpoint(state,run/'best.pt')
            save_checkpoint(state,run/'last.pt')
            previous=time.perf_counter()-started
            with (run/'epochs.jsonl').open('a') as f:f.write(json.dumps({'epoch':epoch,'checkpoint':name,'training_weighted_bce':total/n,'validation_balanced_bce':value,'seconds':previous,**sampling_record})+'\n')
            print(f'epoch {epoch+1}: weighted train BCE={total/n:.6f}; balanced validation BCE={value:.6f}; seconds={previous:.1f}',flush=True)
        duration=torch.tensor(previous,device=device,dtype=torch.float64);dist.broadcast(duration,0);previous=float(duration)
        dist.barrier()
        completed_epochs=epoch+1
        if early_stopping and epoch-best_epoch>=c['training']['patience']:break
    if rank==0:
        from .evaluate import select_thresholds
        probabilities=predict(c,run/'best.pt','validation',cache=cache)
        thresholds=select_thresholds(np.asarray(va.y),probabilities,c['training']['threshold_sensitivity'],va.valid)
        write_json(run/'thresholds.json',{'fit_split':'validation','checkpoint_sha256':file_hash(run/'best.pt'),'horizons':c['features']['horizons_hours'],'thresholds':thresholds})
        write_json(run/'selection.json',{'best_epoch':best_epoch,'validation_balanced_bce':best,'checkpoint':'best.pt',
                                        'completed_epochs':completed_epochs,'early_stopping':early_stopping})
        write_json(run/'session_progress.json',{'status':'complete','selection_finalized':True,'completed_epochs':completed_epochs})
    dist.barrier();return run
