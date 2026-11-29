import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from .common import file_hash, targets, write_json


def select_thresholds(y,p,sensitivity,valid=None):
    valid=np.ones(y.shape,dtype=bool) if valid is None else np.asarray(valid,dtype=bool)
    result=[]
    for j in range(y.shape[1]):
        eligible_rows=valid[:,j]
        if len(np.unique(y[eligible_rows,j]))!=2:raise ValueError('Threshold selection needs both validation classes')
        precision,recall,threshold=precision_recall_curve(y[eligible_rows,j],p[eligible_rows,j])
        eligible=np.flatnonzero(recall[:-1]>=sensitivity)
        # Highest threshold satisfying the requested validation sensitivity.
        result.append(float(threshold[eligible[-1]]) if len(eligible) else 0.)
    return result


def metric_values(y,p,threshold,weight=None):
    if weight is None:weight=np.ones(len(y))
    pos=np.sum(weight*y);neg=np.sum(weight*(1-y))
    if pos==0 or neg==0:return {'auprc':None,'auroc':None,'sensitivity':None}
    return {'auprc':float(average_precision_score(y,p,sample_weight=weight)),
            'auroc':float(roc_auc_score(y,p,sample_weight=weight)),
            'sensitivity':float(np.sum(weight*y*(p>=threshold))/pos)}


def metrics(meta,y,p,thresholds,horizons,repetitions,seed,valid=None):
    valid=np.ones(y.shape,dtype=bool) if valid is None else np.asarray(valid,dtype=bool)
    rng=np.random.default_rng(seed)
    # Resampling patient multiplicities, not bins, retains every stay of a sampled patient.
    bootstrap={};populations={}
    for j,h in enumerate(horizons):
        selected=valid[:,j]
        population=meta.loc[selected]
        counts=population.groupby('stay_id').stay_id.transform('size').to_numpy()
        patient_ids,inverse=np.unique(population.subject_id.to_numpy(),return_inverse=True)
        populations[j]={'patient_ids':patient_ids,'inverse':inverse,'y':y[selected,j],'p':p[selected,j]}
        for name,w in [('bin',np.ones(len(population))),('stay_balanced',1./counts)]:
            point=metric_values(y[selected,j],p[selected,j],thresholds[j],w)
            bootstrap[(j,name)]={'point':point,'weight':w,'samples':{k:[] for k in point}}
    for r in range(repetitions):
        for j,population in populations.items():
            n=len(population['patient_ids'])
            if not n:continue
            sample=rng.integers(0,n,size=n)
            multiplicity=np.bincount(sample,minlength=n)[population['inverse']]
            for name in ['bin','stay_balanced']:
                record=bootstrap[(j,name)]
                values=metric_values(population['y'],population['p'],thresholds[j],multiplicity*record['weight'])
                for metric,value in values.items():
                    if value is not None:record['samples'][metric].append(value)
        if (r+1)%50==0:print('Patient bootstrap',r+1,'/',repetitions,flush=True)
    rows=[]
    for (j,name),record in bootstrap.items():
        for metric,value in record['point'].items():
            samples=record['samples'][metric]
            interval=np.quantile(samples,[.025,.975]) if samples else [None,None]
            rows.append({'horizon_hours':horizons[j],'weighting':name,'metric':metric,'value':value,
                         'ci_low':interval[0],'ci_high':interval[1],'valid_bootstrap_repetitions':len(samples),
                         'windows':int(valid[:,j].sum()),'excluded_beyond_discharge':int((~valid[:,j]).sum()),
                         'patients':int(meta.loc[valid[:,j],'subject_id'].nunique()),
                         'positive_prevalence':float(y[valid[:,j],j].mean()) if valid[:,j].any() else None,
                         'threshold':thresholds[j]})
    return pd.DataFrame(rows)


def clinical_metrics(meta,y,p,thresholds,horizons,valid=None):
    valid=np.ones(y.shape,dtype=bool) if valid is None else np.asarray(valid,dtype=bool)
    rows=[]
    for j,h in enumerate(horizons):
        frame=meta.loc[valid[:,j]].copy();frame['alert']=p[valid[:,j],j]>=thresholds[j];frame['target']=y[valid[:,j],j]
        detected=0;lead=[];false_alarms=0;days=0;positive_stays=0
        for _,g in frame.groupby('stay_id'):
            g=g.sort_values('prediction_time')
            positive_stays+=int(g.positive.iloc[0])
            hits=g[g.alert & (g.target==1)]
            if g.positive.iloc[0] and not hits.empty:
                detected+=1;lead.append((g.onset_time.iloc[0]-hits.prediction_time.iloc[0]).total_seconds()/3600)
            gap=g.prediction_time.diff()>pd.Timedelta(minutes=30)
            new_alert=g.alert & (~g.alert.shift(fill_value=False) | gap)
            false_alarms+=int((new_alert & (g.target==0)).sum())
            days+=len(g)*.5/24
        rows.append({'horizon_hours':h,'event_sensitivity':detected/positive_stays if positive_stays else None,
                     'positive_stays':positive_stays,'detected_stays':detected,
                     'median_first_warning_lead_hours':float(np.median(lead)) if lead else None,
                     'false_alarm_episodes_per_observed_patient_day':false_alarms/days if days else None,
                     'alarm_episode_rule':'threshold upcrossing or gap over 30 minutes; false if onset not within horizon; no cooldown'})
    return pd.DataFrame(rows)


def evaluate(c,checkpoint,cache=None,repetitions=None):
    from .train import predict, load_checkpoint, load_validity
    root=Path(c['paths']['processed']);run=Path(checkpoint).parent
    state=load_checkpoint(checkpoint,'cpu');m=state['metadata'];kind=m['kind']
    threshold=json.loads((run/'thresholds.json').read_text())
    if threshold['checkpoint_sha256']!=file_hash(checkpoint):raise ValueError('Thresholds belong to another checkpoint')
    p=predict(c,checkpoint,'test',cache)
    if kind=='stage2':
        cache=Path(cache or m['cache'])
        meta=pd.read_parquet(cache/'test'/'events.parquet')
        y=np.load(cache/'test'/'y.npy')
        name='stage2_grid' if c['features'].get('stage2_sampling')=='grid' else 'exact_lab_events'
    else:
        meta=pd.read_parquet(root/'arrays'/'test'/'meta.parquet')
        y=np.load(root/'arrays'/'test'/'y.npy',mmap_mode='r');name='bins'
    reps=c['training']['bootstrap_repetitions'] if repetitions is None else repetitions
    valid=load_validity(cache/'test' if kind=='stage2' else root/'arrays/test',y,c['features'].get('forecast_cutoff','none'))
    result=metrics(meta,y,p,threshold['thresholds'],c['features']['horizons_hours'],reps,c['seed'],valid)
    result.to_csv(run/f'test_metrics_{name}.csv',index=False)
    if name=='bins':clinical_metrics(meta,y,p,threshold['thresholds'],c['features']['horizons_hours'],valid).to_csv(run/'test_clinical_metrics.csv',index=False)
    predictions=meta.copy()
    for j,h in enumerate(c['features']['horizons_hours']):predictions[f'p_{h}']=p[:,j];predictions[f'y_{h}']=y[:,j];predictions[f'valid_{h}']=valid[:,j]
    predictions.to_parquet(run/f'test_predictions_{name}.parquet',index=False)
    write_json(run/'evaluation.json',{'checkpoint_sha256':file_hash(checkpoint),'split':'test','dataset':name,
                                      'threshold_split':'validation','cluster_level':'patient','bootstrap_repetitions':reps})
    return result


def workflow_predictions(c,stage1_checkpoint,stage2_checkpoint,cache,split):
    """Sample the event-driven risk stream on the common grid.

    Stage 1 runs continuously. After an event, the most recent Stage 2 risk is
    held until the next event or the lookback expires; before refinement and
    after expiration use Stage 1. Exact event results are reported separately.
    """
    from .train import predict
    root=Path(c['paths']['processed']);cache=Path(cache)
    ci=json.loads((cache/'manifest.json').read_text())
    if ci['checkpoint_sha256']!=file_hash(stage1_checkpoint):raise ValueError('Stage 1 checkpoint/cache mismatch')
    p1=np.load(cache/split/'stage1_probabilities.npy')
    p2=predict(c,stage2_checkpoint,split,cache)
    meta=pd.read_parquet(root/'arrays'/split/'meta.parquet')
    events=pd.read_parquet(cache/split/'events.parquet')
    if c['features'].get('stage2_sampling')=='grid':
        indices=np.load(cache/split/'indices.npy')
        if len(np.unique(indices))!=len(indices):raise ValueError('Duplicate Stage 2 grid predictions')
        if not np.array_equal(meta.prediction_time.iloc[indices].to_numpy(),events.prediction_time.to_numpy()):raise ValueError('Stage 2 grid times do not match')
        result=np.array(p1,copy=True);result[indices]=p2
        return meta,result
    ev=events[['stay_id','prediction_time']].copy();ev['event_index']=np.arange(len(events))
    joined=pd.merge_asof(meta.assign(original_index=np.arange(len(meta))).sort_values('prediction_time'),
                         ev.rename(columns={'prediction_time':'event_time'}).sort_values('event_time'),by='stay_id',
                         left_on='prediction_time',right_on='event_time',direction='backward',
                         tolerance=pd.Timedelta(hours=c['features']['lab_lookback_hours'])).sort_values('original_index')
    result=np.array(p1,copy=True);mask=joined.event_index.notna().to_numpy()
    result[mask]=p2[joined.loc[mask,'event_index'].to_numpy(dtype=int)]
    return meta,result


def evaluate_workflow(c,stage1,stage2,cache,repetitions=None):
    from .train import load_validity
    root=Path(c['paths']['processed']);run=Path(stage2).parent
    _,val=workflow_predictions(c,stage1,stage2,cache,'validation')
    validation_y=np.load(root/'arrays/validation/y.npy',mmap_mode='r')
    validation_valid=load_validity(root/'arrays/validation',validation_y,c['features'].get('forecast_cutoff','none'))
    thresholds=select_thresholds(validation_y,val,c['training']['threshold_sensitivity'],validation_valid)
    th={'fit_split':'validation','policy':('refresh_stage2_every_bin_after_first_lab; expire_values_not_activation' if c['features'].get('stage2_sampling')=='grid' else 'hold_latest_refinement_until_lab_lookback_expiry'),
        'stage1_sha256':file_hash(stage1),'stage2_sha256':file_hash(stage2),'thresholds':thresholds}
    prior=run/'workflow_thresholds.json'
    if prior.exists() and json.loads(prior.read_text())!=th:raise ValueError('Previously locked workflow thresholds differ')
    write_json(prior,th)
    meta,p=workflow_predictions(c,stage1,stage2,cache,'test')
    y=np.load(root/'arrays'/'test'/'y.npy',mmap_mode='r')
    valid=load_validity(root/'arrays/test',y,c['features'].get('forecast_cutoff','none'))
    result=metrics(meta,y,p,thresholds,c['features']['horizons_hours'],c['training']['bootstrap_repetitions'] if repetitions is None else repetitions,c['seed'],valid)
    result.to_csv(run/'test_metrics_workflow_bins.csv',index=False)
    clinical_metrics(meta,y,p,thresholds,c['features']['horizons_hours'],valid).to_csv(run/'test_workflow_clinical_metrics.csv',index=False)
    for j,h in enumerate(c['features']['horizons_hours']):meta[f'p_{h}']=p[:,j];meta[f'y_{h}']=y[:,j];meta[f'valid_{h}']=valid[:,j]
    meta.to_parquet(run/'test_predictions_workflow_bins.parquet',index=False)
    return result


def transitions(c,stage1,stage2,cache):
    from .train import predict,load_validity
    root=Path(cache);run=Path(stage2).parent
    p1=np.load(root/'test'/'stage1_probabilities.npy')[np.load(root/'test'/'indices.npy')]
    p2=predict(c,stage2,'test',cache)
    y=np.load(root/'test'/'y.npy')
    valid=load_validity(root/'test',y,c['features'].get('forecast_cutoff','none'))
    t1=json.loads((Path(stage1).parent/'thresholds.json').read_text())['thresholds']
    t2=json.loads((Path(stage2).parent/'thresholds.json').read_text())['thresholds']
    a=p1>=np.array(t1);b=p2>=np.array(t2)
    rows=[]
    for j,h in enumerate(c['features']['horizons_hours']):
        rows.append({'horizon_hours':h,'FN_to_TP':int((valid[:,j]&(y[:,j]==1)&~a[:,j]&b[:,j]).sum()),
                     'TP_to_FN':int((valid[:,j]&(y[:,j]==1)&a[:,j]&~b[:,j]).sum()),
                     'TN_to_FP':int((valid[:,j]&(y[:,j]==0)&~a[:,j]&b[:,j]).sum()),
                     'FP_to_TN':int((valid[:,j]&(y[:,j]==0)&a[:,j]&~b[:,j]).sum()),
                     'eligible_windows':int(valid[:,j].sum()),
                     'samples':('matched post-lab prediction bins' if c['features'].get('stage2_sampling')=='grid' else 'matched exact lab events')+'; Stage 1 thresholds selected on validation bins'})
    pd.DataFrame(rows).to_csv(run/'stage1_to_stage2_transitions.csv',index=False)
