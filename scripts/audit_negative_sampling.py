#!/usr/bin/env python3
"""Audit per-stay/head epoch plans on real training metadata; no model fitting."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sepsis_rerun.common import load_config, write_json
from sepsis_rerun.sampling import training_plan, head_mask, plan_hash
from sepsis_rerun.train import class_counts
from sepsis_rerun.lead_time import configure_lead_time


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    pointer=json.loads(Path('report/latest_training_data.json').read_text())
    c,_=configure_lead_time(load_config(pointer['source_config']),prepare_data=False)
    c['training']['negative_sampling']='per_stay_head'
    datasets=[('stage1', 'all_heads',Path(pointer['data_root'])/'arrays/train'),
              ('stage2', 'all_heads',Path(pointer['data_root'])/'stage2_inputs/train')]
    datasets += [('stage1',f'head_{h}h',Path(p['root'])/'arrays/train') for h,p in pointer['projections'].items()]
    counts=[];epochs=[]
    for stage,scope,root in datasets:
        ds=SimpleNamespace(root=root,y=np.load(root/'y.npy',mmap_mode='r'),
                           valid=np.load(root/'valid.npy',mmap_mode='r'),
                           sample_weights=np.load(root/'sample_weights.npy',mmap_mode='r'))
        if stage=='stage2':ds.cache=root
        meta=pd.read_parquet(root/('events.parquet' if stage=='stage2' else 'meta.parquet'),columns=['stay_id','positive'])
        info=json.loads((root/'manifest.json').read_text());c['features']['horizons_hours']=info['horizons']
        planner=training_plan(ds,c);pos,old_neg=class_counts(ds)
        for j,h in enumerate(info['horizons']):
            counts.append({'stage':stage,'scope':scope,'head_hours':h,
                           'positive_candidate_windows':int(((ds.y[:,j]>0)&ds.valid[:,j]).sum()),
                           'positive_effective_weight':pos[j], 'negative_candidate_windows':int(old_neg[j]),
                           'negative_samples_per_epoch':int(planner.negative_counts[j]),
                           'old_positive_multiplier':old_neg[j]/pos[j],
                           'new_positive_multiplier':planner.negative_counts[j]/pos[j]})
        for epoch in range(3):
            plan=planner.epoch(epoch);rows=plan[:,0]
            masks=np.array([head_mask(bits,ds.y.shape[1]) for bits in plan[:,1]])
            if (masks & ~ds.valid[rows]).any():raise ValueError('Selected ineligible head')
            actual_negative=[]
            for j in range(ds.y.shape[1]):
                negrows=rows[masks[:,j] & (meta.positive.to_numpy()[rows]==0)]
                stays=meta.stay_id.to_numpy()[negrows]
                expected=meta.loc[meta.positive.eq(0)&ds.valid[:,j],'stay_id'].unique()
                if len(stays)!=len(expected) or len(np.unique(stays))!=len(stays) or set(stays)!=set(expected):
                    raise ValueError('Not exactly one negative per eligible stay/head')
                actual_negative.append(len(negrows))
                positives=rows[masks[:,j] & (meta.positive.to_numpy()[rows]==1)]
                expected_p=np.flatnonzero((ds.y[:,j]>0)&ds.valid[:,j])
                np.testing.assert_array_equal(positives,expected_p)
            assert plan_hash(planner.epoch(epoch))==plan_hash(plan)
            epochs.append({'stage':stage,'scope':scope,'epoch':epoch+1,'candidate_windows':int(ds.valid.any(1).sum()),
                           'sampled_input_windows':len(rows),'global_batch_1024_steps':int(np.ceil(len(rows)/1024)),
                           'plan_sha256':plan_hash(plan),'one_negative_per_stay_head':True,
                           'positive_rows_and_masks_unchanged':True})
        print(stage,scope,epochs[-1]['sampled_input_windows'],'sampled inputs',flush=True)
    pd.DataFrame(counts).to_csv('report/negative_sampling_counts.csv',index=False)
    pd.DataFrame(epochs).to_csv('report/negative_sampling_epoch_examples.csv',index=False)
    write_json('report/negative_sampling_audit.json',{'policy':'per_stay_head','dataset_id':pointer['dataset_id'],
        'training_only':True,'epochs_verified':3,'counts':counts,'epoch_examples':epochs,
        'model_training_started':False,'feature_arrays_modified':False,'validation_sampling':'all eligible windows unchanged'})


if __name__=='__main__':main()
