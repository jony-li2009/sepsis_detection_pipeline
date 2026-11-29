"""Validation-only checkpoint review; optional comparable train evaluation."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score
from torch.utils.data import DataLoader,Subset
from .common import file_hash,write_json
from .evaluate import select_thresholds
from .train import Windows,collate,device_for,make_model,load_checkpoint,load_validity


def loss_values(y,z,valid,pos_weight,sample_weights=None):
    """Stable logit BCE, preserving very confident incorrect predictions."""
    y=np.asarray(y);z=np.asarray(z,dtype=np.float64);valid=np.asarray(valid,dtype=bool)
    rows=[]
    for j in range(y.shape[1]):
        a=valid[:,j];target=y[a,j];logits=z[a,j]
        if not np.isfinite(logits).all():raise ValueError('Nonfinite eligible logits')
        positive=target==1;negative=target==0
        if not positive.any() or not negative.any():raise ValueError('Both classes required for checkpoint review')
        w=np.ones(len(target)) if sample_weights is None else np.asarray(sample_weights)[a].astype('float64')
        lp=float(np.average(np.logaddexp(0,-logits[positive]),weights=w[positive]));ln=float(np.average(np.logaddexp(0,logits[negative]),weights=w[negative]))
        P=int(positive.sum());N=int(negative.sum())
        effective_p=float(w[positive].sum());effective_n=float(w[negative].sum())
        rows.append({'positive_targets':P,'negative_targets':N,'positive_mean_bce':lp,'negative_mean_bce':ln,
                     'balanced_bce':(lp+ln)/2,'ordinary_bce':(effective_p*lp+effective_n*ln)/(effective_p+effective_n),
                     'weighted_bce_using_training_weights':(pos_weight[j]*effective_p*lp+effective_n*ln)/(effective_p+effective_n)})
        if sample_weights is not None:rows[-1].update(effective_positive_weight=effective_p,effective_negative_weight=effective_n)
    return rows


def calibration(y,p,bins=10):
    groups=np.minimum((p*bins).astype(int),bins-1)
    records=[];ece=0.
    for k in range(bins):
        mask=groups==k
        if not mask.any():continue
        predicted=float(p[mask].mean());observed=float(y[mask].mean());n=int(mask.sum())
        ece+=n/len(y)*abs(predicted-observed)
        records.append({'bin':k,'lower':k/bins,'upper':(k+1)/bins,'windows':n,'mean_score':predicted,'observed_rate':observed})
    return ece,records


@torch.no_grad()
def infer_logits(c,checkpoint,split,output):
    if split not in ['train','validation']:raise ValueError('Review never accesses test')
    state=load_checkpoint(checkpoint,'cpu');m=state['metadata'];root=Path(c['paths']['processed'])
    identity=json.loads((root/'manifest.json').read_text())
    if m['dataset_id']!=identity['dataset_id'] or m['split_id']!=identity['split_id']:raise ValueError('Checkpoint/data identity mismatch')
    if m['kind'] not in ['stage1','single_tft','lstm']:raise ValueError('This review handles sequence models; Stage 2 needs its frozen cache')
    ds=Windows(root,split,m['kind']);device=device_for(c)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest={'checkpoint_sha256':file_hash(checkpoint),'dataset_id':m['dataset_id'],'split_id':m['split_id'],
              'split':split,'device':str(device),'batch_size':c['training']['batch_size'],'rows':len(ds)}
    array=output/'logits.npy';marker=output/'complete.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['identity']!=manifest:raise ValueError('Cached evaluation settings differ; choose another output directory')
        if file_hash(array)!=old['logits_sha256']:raise ValueError('Cached logits checksum mismatch')
        return np.load(array,mmap_mode='r')
    model=make_model(m['kind'],m['info'],m['hyperparameters']).to(device)
    model.load_state_dict(state['state_dict']);model.eval()
    rows=np.flatnonzero(ds.valid.any(1))
    loader=DataLoader(Subset(ds,rows),batch_size=c['training']['batch_size'],shuffle=False,num_workers=0,collate_fn=collate)
    temporary=output/'logits.partial.npy'
    result=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,shape=ds.y.shape);result[:]=np.nan
    print(checkpoint.name,split,'on',device,'eligible windows',len(rows),flush=True)
    for step,batch in enumerate(loader,1):
        x,cat,lengths,_,indices=batch
        logits,_=model(x.to(device),cat.to(device),lengths.to(device))
        result[indices.numpy()]=logits.cpu().numpy()
        if step%200==0 or step==len(loader):print('evaluation batch',step,'/',len(loader),flush=True)
    result.flush();del result
    temporary.replace(array)
    write_json(marker,{'identity':manifest,'logits_sha256':file_hash(array)})
    return np.load(array,mmap_mode='r')


def review(checkpoints,output,device='auto',batch_size=256,data_root=None,include_train=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    metrics=[];reliability=[];summaries=[];reference=None
    for checkpoint in checkpoints:
        checkpoint=Path(checkpoint);state=load_checkpoint(checkpoint,'cpu');m=state['metadata']
        key=(m['dataset_id'],m['split_id'],m['kind'],tuple(m['info']['horizons']))
        if reference is not None and key!=reference:raise ValueError('Compare checkpoints from the same dataset, split and model family')
        reference=key;checksum=file_hash(checkpoint);c=copy.deepcopy(m['config'])
        c['training'].update(accelerator=device,batch_size=batch_size)
        if data_root:c['paths']['processed']=str(data_root)
        root=Path(c['paths']['processed']);horizons=m['info']['horizons'];weights=m['pos_weight']
        bysplit={}
        for split in ['validation']+(['train'] if include_train else []):
            logits=infer_logits(c,checkpoint,split,output/checkpoint.stem/split)
            y=np.load(root/'arrays'/split/'y.npy',mmap_mode='r')
            valid=load_validity(root/'arrays'/split,y,c['features'].get('forecast_cutoff','none'))
            from .train import load_sample_weights
            info=json.loads((root/'arrays'/split/'manifest.json').read_text())
            sample_weights=load_sample_weights(root/'arrays'/split,len(y),info.get('sample_weights_format'))
            losses=loss_values(y,logits,valid,weights,sample_weights);bysplit[split]=float(np.mean([r['balanced_bce'] for r in losses]))
            # Metrics and operating points are fitted/reviewed only on validation.
            if split=='validation':
                p=expit(np.asarray(logits,dtype=np.float64))
                thresholds=select_thresholds(y,p,c['training']['threshold_sensitivity'],valid)
                meta=pd.read_parquet(root/'arrays/validation/meta.parquet',columns=['subject_id','stay_id'])
            for j,h in enumerate(horizons):
                row={'checkpoint':checkpoint.name,'checkpoint_sha256':checksum,'epoch':int(state['epoch'])+1,
                     'split':split,'horizon_hours':h,'training_pos_weight':weights[j],**losses[j]}
                if split=='validation':
                    a=valid[:,j];target=np.asarray(y[a,j]);prob=p[a,j];alert=prob>=thresholds[j]
                    tp=int(((target==1)&alert).sum());fp=int(((target==0)&alert).sum())
                    _,inverse,counts=np.unique(meta.stay_id.to_numpy()[a],return_inverse=True,return_counts=True)
                    stay_weights=1/counts[inverse]
                    ece,bins=calibration(target,prob)
                    row.update(auprc=float(average_precision_score(target,prob)),auroc=float(roc_auc_score(target,prob)),
                               stay_balanced_auprc=float(average_precision_score(target,prob,sample_weight=stay_weights)),
                               stay_balanced_auroc=float(roc_auc_score(target,prob,sample_weight=stay_weights)),
                               stay_balanced_prevalence=float(np.average(target,weights=stay_weights)),stays=int(len(counts)),
                               prevalence=float(target.mean()),brier_score=float(np.mean((prob-target)**2)),ece_10_bins=ece,
                               validation_fitted_threshold=thresholds[j],sensitivity=tp/int((target==1).sum()),
                               precision=tp/(tp+fp) if tp+fp else None,
                               patients=int(len(np.unique(meta.subject_id.to_numpy()[a]))))
                    reliability.extend({'checkpoint':checkpoint.name,'epoch':int(state['epoch'])+1,'horizon_hours':h,**b} for b in bins)
                metrics.append(row)
        summaries.append({'checkpoint':checkpoint.name,'epoch':int(state['epoch'])+1,
                          'validation_mean_balanced_bce':bysplit['validation'],
                          'recorded_validation_balanced_bce':state.get('validation_balanced_bce'),
                          'validation_bce_difference_from_recorded':bysplit['validation']-state['validation_balanced_bce'] if 'validation_balanced_bce' in state else None,
                          'train_mean_balanced_bce_eval_mode':bysplit.get('train')})
    if not summaries:raise ValueError('No checkpoints found')
    pd.DataFrame(metrics).to_csv(output/'per_horizon_metrics.csv',index=False)
    pd.DataFrame(reliability).to_csv(output/'reliability_bins.csv',index=False)
    summary=pd.DataFrame(summaries).sort_values('epoch');summary.to_csv(output/'epoch_summary.csv',index=False)
    write_json(output/'review.json',{'scope':'Validation checkpoint diagnostics; test data not accessed','test_accessed':False,
                                    'train_evaluation_included':include_train,'dataset_id':reference[0],'split_id':reference[1],
                                    'model':reference[2],'device':device,'batch_size':batch_size,
                                    'operating_points':'Thresholds fitted on each checkpoint validation predictions; in-sample validation metrics',
                                    'calibration':'Raw weighted-loss model scores; no calibration fitted. Brier/ECE are descriptive under observed validation prevalence.',
                                    'uncertainty':'Point estimates for checkpoint diagnostics; no confidence intervals or final test claims',
                                    'selection':'No new model-selection rule or test evaluation performed; compare diagnostics before locking selection'})
    print(summary.to_string(index=False),flush=True)
    return summary
