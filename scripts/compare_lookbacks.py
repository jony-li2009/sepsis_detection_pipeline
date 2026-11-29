"""Select lookback on a common validation population; never access test here."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from sepsis_rerun.common import load_config,file_hash,write_json


def common_comparison(frames,horizons):
    keys=['subject_id','stay_id','prediction_time']
    common=frames[0][keys].copy()
    for f in frames[1:]:common=common.merge(f[keys],on=keys,validate='one_to_one')
    common=common.sort_values(keys).reset_index(drop=True)
    if common.empty:raise ValueError('No common validation timestamps')
    aligned=[common.merge(f,on=keys,validate='one_to_one') for f in frames]
    reference=aligned[0][[f'y_{h}' for h in horizons]].to_numpy()
    valid_cols=[f'valid_{h}' for h in horizons]
    reference_valid=(aligned[0][valid_cols].to_numpy(dtype=bool) if all(x in aligned[0] for x in valid_cols) else np.ones(reference.shape,dtype=bool))
    rows=[]
    for j,f in enumerate(aligned):
        y=f[[f'y_{h}' for h in horizons]].to_numpy()
        if not np.array_equal(y,reference):raise ValueError('Lookback labels disagree on common timestamps')
        valid=f[valid_cols].to_numpy(dtype=bool) if all(x in f for x in valid_cols) else np.ones(y.shape,dtype=bool)
        if not np.array_equal(valid,reference_valid):raise ValueError('Lookback horizon eligibility differs on common timestamps')
        for k,h in enumerate(horizons):
            keep=valid[:,k];selected=f.loc[keep];target=y[keep,k]
            p=np.clip(selected[f'p_{h}'].to_numpy(),1e-7,1-1e-7)
            if len(np.unique(target))!=2:raise ValueError('Common validation horizon lacks both classes')
            loss=-(target*np.log(p)+(1-target)*np.log1p(-p))
            rows.append({'variant':j,'horizon_hours':h,'windows':len(selected),'patients':int(selected.subject_id.nunique()),
                         'stays':int(selected.stay_id.nunique()),'positive_prevalence':float(target.mean()),
                         'excluded_beyond_discharge':int((~keep).sum()),
                         'balanced_bce':float((loss[target==1].mean()+loss[target==0].mean())/2),
                         'auprc':float(average_precision_score(target,p)),
                         'auroc':float(roc_auc_score(target,p))})
    return pd.DataFrame(rows)


def main():
    from sepsis_rerun.train import predict,load_checkpoint,load_validity
    from sepsis_rerun.evaluate import workflow_predictions
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',action='append',required=True)
    parser.add_argument('--checkpoint',action='append',help='Matching sequence-model checkpoint; same model family across histories')
    parser.add_argument('--prefix',action='append',help='Alternatively load selected checkpoints from each run prefix')
    parser.add_argument('--model',choices=['stage1','lstm','single_tft'],default='stage1')
    parser.add_argument('--workflow',action='store_true',help='Use each prefix\'s selected Stage 1 and Stage 2 workflow')
    parser.add_argument('--stage2',action='append',help='Optional matching refinement checkpoint for each Stage 1 variant')
    parser.add_argument('--output',default='artifacts/lookback_validation')
    args=parser.parse_args()
    if bool(args.checkpoint)==bool(args.prefix):parser.error('Provide checkpoint paths or run prefixes')
    if args.prefix:
        if len(args.prefix)!=len(args.config):parser.error('Provide one prefix per config')
        if args.workflow and args.model!='stage1':parser.error('Workflow requires model stage1')
        args.checkpoint=[]
        if args.workflow:args.stage2=[]
        for config_path,prefix in zip(args.config,args.prefix):
            runs=Path(load_config(config_path)['paths']['runs'])
            selected=json.loads((runs/(prefix+'-'+args.model+'-search.json')).read_text())['selected_run']
            args.checkpoint.append(str(runs/selected/'best.pt'))
            if args.workflow:
                selected2=json.loads((runs/(prefix+'-stage2-search.json')).read_text())['selected_run']
                args.stage2.append(str(runs/selected2/'best.pt'))
    elif args.workflow:parser.error('With explicit paths, supply matching --stage2 paths instead of --workflow')
    if len(args.config)!=len(args.checkpoint) or len(args.config)<2:
        parser.error('Provide at least two paired configs and checkpoints')
    if args.stage2 and len(args.stage2)!=len(args.config):parser.error('Provide one Stage 2 checkpoint per config')
    frames=[];metadata=[];kind=None;split_id=None;horizons=None
    for j,(config_path,checkpoint) in enumerate(zip(args.config,args.checkpoint)):
        c=load_config(config_path);state=load_checkpoint(checkpoint,'cpu')['metadata']
        if state['kind'] not in ['stage1','single_tft','lstm']:raise ValueError('Compare sequence models or their complete Stage 1/2 workflows')
        if kind is not None and state['kind']!=kind:raise ValueError('Use the same model family for all lookbacks')
        kind=state['kind']
        if split_id is not None and state['split_id']!=split_id:raise ValueError('Patient partitions differ')
        split_id=state['split_id']
        if horizons is not None and horizons!=c['features']['horizons_hours']:raise ValueError('Clinical horizons differ')
        horizons=c['features']['horizons_hours'];root=Path(c['paths']['processed'])
        f=pd.read_parquet(root/'arrays/validation/meta.parquet')
        if args.stage2:
            if kind!='stage1':raise ValueError('Workflow comparisons require Stage 1 checkpoints')
            cache=load_checkpoint(args.stage2[j],'cpu')['metadata']['cache']
            _,p=workflow_predictions(c,checkpoint,args.stage2[j],cache,'validation')
        else:p=predict(c,checkpoint,'validation')
        y=np.load(root/'arrays/validation/y.npy',mmap_mode='r')
        valid=load_validity(root/'arrays/validation',y,c['features'].get('forecast_cutoff','none'))
        for k,h in enumerate(horizons):f[f'y_{h}']=y[:,k];f[f'p_{h}']=p[:,k];f[f'valid_{h}']=valid[:,k]
        frames.append(f)
        metadata.append({'config':config_path,'checkpoint':checkpoint,'checkpoint_sha256':file_hash(checkpoint),
                         'stage2':args.stage2[j] if args.stage2 else None,
                         'history_bins':c['features']['max_encoder_length'],'history_hours':c['features']['max_encoder_length']*.5,
                         'own_validation_windows':len(f),'dataset_id':state['dataset_id']})
    result=common_comparison(frames,horizons)
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    result.to_csv(dest/'common_validation_metrics.csv',index=False)
    scores=result.groupby('variant').balanced_bce.mean()
    winner=int(scores.idxmin())
    write_json(dest/'selection.json',{'split':'validation','test_accessed':False,
                                     'criterion':'Mean balanced BCE over clinical horizons on common patient/stay/timestamps',
                                     'patient_split_id':split_id,'model':kind,'workflow':bool(args.stage2),
                                     'variants':metadata,'selected_variant':winner,'selected_config':metadata[winner]['config'],
                                     'common_validation_mean_balanced_bce':{str(k):float(v) for k,v in scores.items()}})
    print(result.to_string(index=False));print('Selected config:',metadata[winner]['config'])


if __name__=='__main__':main()
