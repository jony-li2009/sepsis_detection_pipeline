import json
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from .common import LABS, digest, file_hash, write_json
from .arrays import normalize
from .prepare import read_parts,stage2_name
from .models import TFTClassifier, LSTMClassifier, LabRefinement, masked_weighted_bce
from .sampling import training_plan, plan_hash


class Windows(Dataset):
    def __init__(self,root,split,kind):
        self.root=Path(root)/'arrays'/split
        self.info=json.loads((self.root/'manifest.json').read_text())
        self.x=np.load(self.root/'x.npy',mmap_mode='r')
        self.cat=np.load(self.root/'cat.npy',mmap_mode='r')
        self.y=np.load(self.root/'y.npy',mmap_mode='r')
        self.valid=load_validity(self.root,self.y,self.info.get('forecast_cutoff','none'))
        self.sample_weights=load_sample_weights(self.root,len(self.y),self.info.get('sample_weights_format'))
        self.start=np.load(self.root/'stay_start.npy',mmap_mode='r')
        self.indices=np.load(self.root/'prediction_indices.npy',mmap_mode='r') if (self.root/'prediction_indices.npy').exists() else np.arange(len(self.y))
        self.maximum=self.info.get('max_encoder_length',12)
        self.minimum=self.info.get('min_encoder_length',1)
        self.kind=kind
        self.feature_count=self.info['vital_feature_count'] if kind=='stage1' else len(self.info['features'])
        self.anchor_x=self.anchor_cat=None
        if self.info.get('positive_history_format')=='separate_windows':
            self.anchor_x=np.load(self.root/'anchor_x.npy',mmap_mode='r')
            self.anchor_cat=np.load(self.root/'anchor_cat.npy',mmap_mode='r')
    def __len__(self):return len(self.y)
    def __getitem__(self,j):
        i=int(self.indices[j])
        if i<0:
            if self.anchor_x is None:raise ValueError('Missing exact-anchor history arrays')
            k=-i-1
            x=np.array(self.anchor_x[k,:,:self.feature_count]);cat=np.array(self.anchor_cat[k])
        else:
            a=max(int(self.start[i]),i-self.maximum+1)
            x=np.array(self.x[a:i+1,:self.feature_count]);cat=np.array(self.cat[a:i+1])
        if len(x)<self.minimum:raise ValueError('Packed prediction lacks required history')
        if self.kind=='lstm':x=fill_vital_window(x,self.info['features'][:self.feature_count])
        return (x,cat,np.array(self.y[j]),j)


def fill_vital_window(x,features):
    """Forward fill only inside this encoder; preserve masks and lab expiry."""
    from .common import VITALS
    mapping={name:j for j,name in enumerate(features)}
    for v in VITALS:
        for suffix in ['mean_val','std_val','last_val','delta_last']:
            col=v+'_'+suffix
            mask=v+('_delta_missing' if suffix=='delta_last' else '_measured_flag')
            absent=x[:,mapping[mask]]>0 if suffix=='delta_last' else x[:,mapping[mask]]==0
            last=0.
            for t in range(len(x)):
                if absent[t]:x[t,mapping[col]]=last
                else:last=x[t,mapping[col]]
    for col in ['shock_index','pulse_pressure']:
        last=0.
        for t in range(len(x)):
            if x[t,mapping[col+'_missing']]>0:x[t,mapping[col]]=last
            else:last=x[t,mapping[col]]
    return x


def collate(rows):
    lengths=torch.tensor([len(z[0]) for z in rows],dtype=torch.long)
    n=int(lengths.max())
    x=torch.zeros(len(rows),n,rows[0][0].shape[1])
    cat=torch.zeros(len(rows),n,rows[0][1].shape[1],dtype=torch.long)
    for j,(v,s,_,_) in enumerate(rows):x[j,:len(v)]=torch.from_numpy(v);cat[j,:len(s)]=torch.from_numpy(s)
    return x,cat,lengths,torch.from_numpy(np.stack([z[2] for z in rows])),torch.tensor([z[3] for z in rows])


class Events(Dataset):
    def __init__(self,root,cache,split):
        self.root=Path(root);self.cache=Path(cache)/split
        self.labs=np.load(self.cache/'labs.npy',mmap_mode='r')
        self.indices=np.load(self.cache/'indices.npy',mmap_mode='r')
        self.y=np.load(self.cache/'y.npy',mmap_mode='r')
        cutoff=json.loads((self.root/'manifest.json').read_text())['config']['features'].get('forecast_cutoff','none')
        self.valid=load_validity(self.cache,self.y,cutoff)
        protocol=json.loads((self.root/'manifest.json').read_text())['config']['features'].get('target_protocol')
        self.sample_weights=load_sample_weights(self.cache,len(self.y),'per_row' if protocol=='lead_time_specialists' else None)
        self.latent=np.load(self.cache/'latent.npy',mmap_mode='r')
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return (np.array(self.latent[self.indices[i]]),np.array(self.labs[i]),np.array(self.y[i]),i)


def load_validity(root,y,cutoff='none'):
    path=Path(root)/'valid.npy'
    if not path.exists():
        if cutoff!='none':raise ValueError('Missing discharge cutoff eligibility')
        return np.ones(y.shape,dtype=bool)
    valid=np.load(path,mmap_mode='r')
    if valid.shape!=y.shape or valid.dtype!=np.bool_:raise ValueError('Invalid horizon eligibility array')
    return valid


def load_sample_weights(root,rows,required=None):
    path=Path(root)/'sample_weights.npy'
    if not path.exists():
        if required:raise ValueError('Missing required per-stay sample weights')
        return None
    weights=np.load(path,mmap_mode='r')
    if weights.shape!=(rows,) or not np.isfinite(weights).all() or (weights<=0).any():
        raise ValueError('Invalid per-row sample weights')
    return weights


def loss_validity(dataset,rows):
    valid=np.array(dataset.valid[rows])
    if dataset.sample_weights is not None:
        valid=valid.astype('float32')*np.asarray(dataset.sample_weights[rows],dtype='float32')[...,None]
    return valid


def class_counts(dataset):
    pos=np.zeros(dataset.y.shape[1],dtype='float64');total=pos.copy()
    for start in range(0,len(dataset.y),200000):
        rows=slice(start,start+200000)
        valid=loss_validity(dataset,rows)
        pos+=np.sum(np.asarray(dataset.y[rows])*valid,axis=0,dtype='float64')
        total+=valid.sum(axis=0,dtype='float64')
    return pos,total-pos


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)


def device_for(c):
    mode=c['training']['accelerator']
    if mode not in ['auto','cuda','mps','cpu']:raise ValueError('accelerator must be auto, cuda, mps or cpu')
    if mode=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but no GPU available')
    if mode=='mps' and not torch.backends.mps.is_available():raise ValueError('Apple MPS requested but unavailable; run from a native macOS Terminal or use --device cpu')
    if mode=='auto':
        mode='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return torch.device(mode)


def make_model(kind,info,hp):
    features=info['features'][:info['vital_feature_count']] if kind=='stage1' else info['features']
    cls=LSTMClassifier if kind=='lstm' else TFTClassifier
    return cls(features,info['categories'],len(info['horizons']),dict(hp,max_encoder_length=info.get('max_encoder_length',12)))


def load_checkpoint(path,device):
    return torch.load(path,map_location=device,weights_only=False)


def save_checkpoint(state,path):
    """Replace only after serialization succeeds, preserving the prior checkpoint."""
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(state,temporary)
    temporary.replace(path)


def restore_rng_state(last,device):
    random.setstate(last['python_rng']);np.random.set_state(last['numpy_rng'])
    torch.set_rng_state(last['torch_rng'].cpu())
    # Checkpoint map_location also moves saved RNG tensors; generators need CPU bytes.
    if device.type=='cuda':torch.cuda.set_rng_state_all([state.cpu() for state in last['cuda_rng']])
    if device.type=='mps' and last.get('mps_rng') is not None:torch.mps.set_rng_state(last['mps_rng'].cpu())


def train(c,kind,run_id,cache=None,resume=False,time_limit_seconds=None):
    session_started=time.perf_counter()
    set_seed(c['seed']);device=device_for(c)
    root=Path(c['paths']['processed']);run=Path(c['paths']['runs'])/run_id
    ds_id=json.loads((root/'manifest.json').read_text())['dataset_id']
    if kind=='stage2':
        if not cache:raise ValueError('Stage 2 requires a frozen Stage 1 cache')
        ci=json.loads((Path(cache)/'manifest.json').read_text())
        if ci['dataset_id']!=ds_id:raise ValueError('Cache belongs to another dataset')
        tr,va=Events(root,cache,'train'),Events(root,cache,'validation')
        info={'latent_size':ci['latent_size'],'horizons':c['features']['horizons_hours']}
        model=LabRefinement(ci['latent_size'],12,len(info['horizons']),c['training'])
    else:
        tr,va=Windows(root,'train',kind),Windows(root,'validation',kind)
        info=tr.info;model=make_model(kind,info,c['training'])
    train_rows=np.flatnonzero(tr.valid.any(axis=1));validation_rows=np.flatnonzero(va.valid.any(axis=1))
    collator=None if kind=='stage2' else collate
    trainloader=DataLoader(Subset(tr,train_rows),batch_size=c['training']['batch_size'],shuffle=True,num_workers=0,collate_fn=collator)
    valloader=DataLoader(Subset(va,validation_rows),batch_size=c['training']['batch_size'],shuffle=False,num_workers=0,collate_fn=collator)
    pos,neg=class_counts(tr);vpos,vneg=class_counts(va)
    negative_plan=training_plan(tr,c)
    if negative_plan is not None:
        neg=negative_plan.negative_counts
        from .distributed import loader
        trainloader,sampler=loader(tr,train_rows,c,kind,0,1,True,negative_plan.epoch(0))
    if ((pos==0)|(neg==0)|(vpos==0)|(vneg==0)).any():raise ValueError('Every training/validation horizon requires both classes')
    weights=torch.tensor(neg/pos,dtype=torch.float32,device=device)
    model.to(device);optimizer=torch.optim.Adam(model.parameters(),lr=c['training']['learning_rate'])
    metadata={'kind':kind,'dataset_id':ds_id,'split_id':json.loads((root/'manifest.json').read_text())['split_id'],
              'seed':c['seed'],'hyperparameters':c['training'],'info':info,'cache':str(cache) if cache else None,
              'cache_id':digest(ci) if kind=='stage2' else None,'pos_weight':(neg/pos).tolist(),
              'criterion':'validation balanced BCE, unweighted per class and horizon','config':c,
              'train_windows':len(train_rows),'validation_windows':len(validation_rows),'validation_positive':vpos.tolist(),
              'forecast_cutoff':c['features'].get('forecast_cutoff','none'),
              'train_valid_targets':(pos+neg).astype(int).tolist(),'validation_valid_targets':(vpos+vneg).astype(int).tolist()}
    if tr.sample_weights is not None:
        metadata.update(criterion='validation balanced BCE with per-stay positive weighting and per-window negative weighting',
                        sample_weighting='inverse eligible positive windows per stay/head; negative windows weight one')
    if negative_plan is not None:
        metadata.update(negative_sampling=negative_plan.metadata(),
                        train_candidate_windows=len(train_rows),train_windows='varies by epoch after selected-head union',
                        sample_weighting='positive inverse windows per stay/head; one sampled negative window per stay/head',
                        effective_training_positive=pos.tolist(),effective_training_negative=neg.tolist())
    run.mkdir(parents=True,exist_ok=True)
    epoch0=0;best=float('inf');best_epoch=-1
    if (run/'run.json').exists():
        old=json.loads((run/'run.json').read_text())
        if digest(old)!=digest(metadata):raise ValueError('Run metadata differs; use a new run ID')
        if not resume:raise ValueError('Run exists; use --resume or a new run ID')
        if (run/'selection.json').exists() and (run/'thresholds.json').exists():
            print('Verified completed run:',run_id,flush=True)
            return run
        if (run/'last.pt').exists():
            last=load_checkpoint(run/'last.pt',device)
            model.load_state_dict(last['state_dict']);optimizer.load_state_dict(last['optimizer'])
            epoch0=last['epoch']+1;best=last['best_score'];best_epoch=last['best_epoch']
            restore_rng_state(last,device)
        else:
            print('No completed epoch checkpoint; restarting the first epoch:',run_id,flush=True)
    else:
        write_json(run/'run.json',metadata)
        (run/'config.yaml').write_text(__import__('yaml').safe_dump(c))
        (run/'environment.txt').write_text(subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True))
    print('Training',kind,'on',device,'train windows',len(tr),'validation windows',len(va),'positive weights',weights.tolist(),flush=True)
    stop=c['training']['epochs'] if epoch0==0 or epoch0-1-best_epoch<c['training']['patience'] else epoch0
    previous_seconds=0.
    if (run/'epochs.jsonl').exists():
        records=[json.loads(row) for row in (run/'epochs.jsonl').read_text().splitlines()]
        if records:previous_seconds=records[-1].get('seconds',0.)
    for epoch in range(epoch0,stop):
        elapsed=time.perf_counter()-session_started
        if time_limit_seconds is not None and (elapsed>=time_limit_seconds or (previous_seconds and elapsed+previous_seconds>time_limit_seconds)):
            write_json(run/'session_progress.json',{'status':'partial','completed_epochs':epoch0 if epoch==epoch0 else epoch,
                       'reason':'Session budget reached or next epoch estimated to exceed it',
                       'selection_finalized':False,'resume':'Repeat the same configuration and run ID'})
            print('Session budget: preserving completed epochs; repeat this run to continue.',flush=True)
            return run
        sampling_record={}
        if negative_plan is not None:
            plan=negative_plan.epoch(epoch);sampler.set_plan(plan);sampler.epoch=epoch
            sampling_record={'negative_sampling':'per_stay_head','sampling_plan_sha256':plan_hash(plan),
                             'sampled_input_windows':len(plan),'negative_targets':neg.astype(int).tolist()}
        model.train();total=0.;n=0;started=time.perf_counter()
        for step,batch in enumerate(trainloader,1):
            if negative_plan is not None:
                batch,valid=batch;valid=valid.to(device)
            else:valid=torch.from_numpy(loss_validity(tr,batch[-1].numpy())).to(device)
            logits,y=forward_batch(model,batch,kind,device)
            loss=masked_weighted_bce(logits,y,valid,weights)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=loss.item()*len(y);n+=len(y)
            interval=c['training'].get('log_every_steps',0)
            if interval and (step%interval==0 or step==len(trainloader)):
                seconds=time.perf_counter()-started
                print(f'epoch {epoch+1} step {step}/{len(trainloader)}: train BCE={total/n:.6f}; elapsed={seconds/60:.1f} min; estimated training time remaining={seconds/step*(len(trainloader)-step)/60:.1f} min',flush=True)
        score=validation_score(model,valloader,kind,device,va.valid,va.sample_weights)
        if score<best:best=score;best_epoch=epoch
        state={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
               'best_score':best,'best_epoch':best_epoch,'metadata':metadata,
               'validation_balanced_bce':score,'training_weighted_bce':total/n,
               'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
               'mps_rng':torch.mps.get_rng_state() if device.type=='mps' else None,'sampling':sampling_record}
        checkpoint=f'epoch_{epoch+1:03d}.pt'
        save_checkpoint(state,run/checkpoint)
        if best_epoch==epoch:save_checkpoint(state,run/'best.pt')
        save_checkpoint(state,run/'last.pt')
        with (run/'epochs.jsonl').open('a') as f:f.write(json.dumps({'epoch':epoch,'checkpoint':checkpoint,'training_weighted_bce':total/n,'validation_balanced_bce':score,'seconds':time.perf_counter()-started,**sampling_record})+'\n')
        print(f'epoch {epoch+1}: weighted train BCE={total/n:.6f}; balanced validation BCE={score:.6f}',flush=True)
        previous_seconds=time.perf_counter()-started
        if epoch-best_epoch>=c['training']['patience']:break
    write_json(run/'selection.json',{'best_epoch':best_epoch,'validation_balanced_bce':best,'checkpoint':'best.pt'})
    from .evaluate import select_thresholds
    probabilities=predict(c,run/'best.pt','validation',cache=cache)
    y=np.asarray(va.y)
    thresholds=select_thresholds(y,probabilities,c['training']['threshold_sensitivity'],va.valid)
    write_json(run/'thresholds.json',{'fit_split':'validation','checkpoint_sha256':file_hash(run/'best.pt'),
                                     'horizons':c['features']['horizons_hours'],'thresholds':thresholds})
    write_json(run/'session_progress.json',{'status':'complete','selection_finalized':True})
    return run


def forward_batch(model,batch,kind,device):
    if kind=='stage2':
        latent,labs,y,_=batch
        return model(latent.to(device),labs.to(device)),y.to(device)
    x,cat,lengths,y,_=batch
    logits,_=model(x.to(device),cat.to(device),lengths.to(device))
    return logits,y.to(device)


@torch.no_grad()
def validation_score(model,loader,kind,device,validity=None,sample_weights=None):
    model.eval();p=n=lp=ln=None
    for batch in loader:
        logits,y=forward_batch(model,batch,kind,device)
        # MPS does not support float64: accumulate balanced validation totals on CPU.
        loss=F.binary_cross_entropy_with_logits(logits,y,reduction='none').cpu().double()
        y=y.cpu()
        valid=torch.ones_like(y) if validity is None else torch.from_numpy(np.array(validity[batch[-1].numpy()])).to(dtype=y.dtype)
        if sample_weights is not None:
            valid=valid*torch.from_numpy(np.array(sample_weights[batch[-1].numpy()]))[:,None]
        v=[(y*valid).sum(0).double(),((1-y)*valid).sum(0).double(),(loss*y*valid).sum(0),(loss*(1-y)*valid).sum(0)]
        if p is None:p,n,lp,ln=v
        else:p+=v[0];n+=v[1];lp+=v[2];ln+=v[3]
    if p is None or ((p==0)|(n==0)).any():raise ValueError('Degenerate validation horizon')
    return float(((lp/p+ln/n)/2).mean().cpu())


@torch.no_grad()
def predict(c,checkpoint,split,cache=None,return_latent=False,output_dir=None):
    device=device_for(c);state=load_checkpoint(checkpoint,device);m=state['metadata'];kind=m['kind']
    root=Path(c['paths']['processed'])
    if m['dataset_id']!=json.loads((root/'manifest.json').read_text())['dataset_id']:raise ValueError('Checkpoint dataset mismatch')
    if kind=='stage2':
        if cache is None:cache=m['cache']
        ci=json.loads((Path(cache)/'manifest.json').read_text())
        if digest(ci)!=m['cache_id']:raise ValueError('Stage 2 cache/checkpoint mismatch')
        ds=Events(root,cache,split);model=LabRefinement(m['info']['latent_size'],12,len(m['info']['horizons']),m['hyperparameters'])
        loader=DataLoader(ds,batch_size=c['training']['batch_size'],shuffle=False,num_workers=0)
    else:
        ds=Windows(root,split,kind);model=make_model(kind,m['info'],m['hyperparameters'])
        loader=DataLoader(ds,batch_size=c['training']['batch_size'],shuffle=False,num_workers=0,collate_fn=collate)
    model.load_state_dict(state['state_dict']);model.to(device).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    def allocate(name,shape):
        if output_dir is None:return np.empty(shape,dtype='float32')
        Path(output_dir).mkdir(parents=True,exist_ok=True)
        return np.lib.format.open_memmap(Path(output_dir)/(name+'.npy'),mode='w+',dtype='float32',shape=shape)
    probabilities=allocate('stage1_probabilities',(len(ds),len(m['info']['horizons'])))
    latent=allocate('latent',(len(ds),m['hyperparameters']['hidden_size'])) if return_latent else None
    for batch in loader:
        if kind=='stage2':logits,y=forward_batch(model,batch,kind,device)
        else:
            x,cat,lengths,_,idx=batch
            logits,z=model(x.to(device),cat.to(device),lengths.to(device))
            if return_latent:latent[idx.numpy()]=z.cpu().numpy()
        idx=batch[-1].numpy()
        probabilities[idx]=logits.sigmoid().cpu().numpy()
    for array in [probabilities,latent]:
        if isinstance(array,np.memmap):array.flush()
    return (probabilities,latent) if return_latent else probabilities


def cache_latents(c,checkpoint,out):
    root=Path(c['paths']['processed']);out=Path(out)
    state=load_checkpoint(checkpoint,'cpu');m=state['metadata']
    if m['kind']!='stage1':raise ValueError('Cache requires a corrected vital-only Stage 1 checkpoint')
    identity={'checkpoint_sha256':file_hash(checkpoint),'dataset_id':m['dataset_id'],
              'latent_size':m['hyperparameters']['hidden_size'],'frozen':True,'eval_mode':True,
              'alignment':('same eligible prediction bin; latent refreshed each bin' if c['features'].get('stage2_sampling')=='grid' else 'latest bin_time <= exact lab storetime')}
    if (out/'manifest.json').exists():
        if json.loads((out/'manifest.json').read_text())!=identity:raise ValueError('Existing cache differs')
        return
    building=out/'building.json'
    if out.exists() and (not building.exists() or json.loads(building.read_text())!=identity):
        raise ValueError('Unrecognized incomplete cache; use a new cache path')
    stats=json.loads((root/'normalization.json').read_text())
    out.mkdir(parents=True,exist_ok=True)
    write_json(building,identity)
    specialist=c['features'].get('target_protocol')=='lead_time_specialists'
    for split in (['train','validation'] if specialist else ['train','validation','test']):
        dest=out/split;dest.mkdir(exist_ok=True)
        marker=dest/'complete.json'
        if marker.exists():
            completed=json.loads(marker.read_text())
            if all((dest/name).is_file() and file_hash(dest/name)==sha for name,sha in completed['files'].items()):
                print('Reusing verified frozen cache split:',split,flush=True)
                continue
            raise ValueError('Completed cache split failed checksum verification: '+split)
        print('Building frozen cache split:',split,flush=True)
        probabilities,latent=predict(c,checkpoint,split,return_latent=True,output_dir=dest)
        del probabilities,latent
        if specialist:
            import shutil
            inputs=root/'stage2_inputs'/split
            for name in ['indices.npy','labs.npy','y.npy','valid.npy','sample_weights.npy','events.parquet']:
                shutil.copy2(inputs/name,dest/name)
            names=['latent.npy','stage1_probabilities.npy','indices.npy','labs.npy','y.npy','valid.npy','sample_weights.npy','events.parquet']
            write_json(marker,{'files':{name:file_hash(dest/name) for name in names}})
            print('Cached frozen specialist latents:',split,flush=True)
            continue
        meta=pd.read_parquet(root/'arrays'/split/'meta.parquet')
        events=list(read_parts(root,stage2_name(c),split))
        if not events:raise ValueError('No lab events for split '+split)
        events=pd.concat(events,ignore_index=True).sort_values(['stay_id','prediction_time']).reset_index(drop=True)
        aligned=pd.merge_asof(events.sort_values('prediction_time'),
                              meta[['stay_id','prediction_time','row_index']].rename(columns={'prediction_time':'latent_time'}).sort_values('latent_time'),
                              by='stay_id',left_on='prediction_time',right_on='latent_time',direction='backward')
        aligned=aligned.sort_values(['stay_id','prediction_time']).reset_index(drop=True)
        if aligned.row_index.isna().any() or (aligned.latent_time>aligned.prediction_time).any():raise ValueError('Invalid as-of latent join')
        if c['features'].get('stage2_sampling')=='grid' and not (aligned.latent_time==aligned.prediction_time).all():raise ValueError('Stage 2 requires the current bin latent')
        indices=aligned.row_index.to_numpy(dtype='int64')
        np.save(dest/'indices.npy',indices)
        labcols=LABS+[x+'_missing' for x in LABS]
        np.save(dest/'labs.npy',normalize(aligned,labcols,stats))
        np.save(dest/'y.npy',aligned[[f'y_{h}' for h in c['features']['horizons_hours']]].to_numpy(dtype='float32'))
        np.save(dest/'valid.npy',aligned[[f'valid_{h}' for h in c['features']['horizons_hours']]].to_numpy(dtype=bool))
        aligned[['subject_id','stay_id','prediction_time','onset_time','outtime','positive','latent_time']].to_parquet(dest/'events.parquet',index=False)
        names=['latent.npy','stage1_probabilities.npy','indices.npy','labs.npy','y.npy','valid.npy','events.parquet']
        write_json(marker,{'files':{name:file_hash(dest/name) for name in names}})
        print('Cached frozen latents:',split,'bins',len(meta),'lab events',len(aligned),flush=True)
    write_json(out/'manifest.json',identity)
    building.unlink()
