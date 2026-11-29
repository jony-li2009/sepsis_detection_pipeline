"""Verify real-data CPU forward/backward paths without fitting scientific models."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from sepsis_rerun.arrays import normalize
from sepsis_rerun.common import LABS, load_config, write_json
from sepsis_rerun.models import LabRefinement,masked_weighted_bce
from sepsis_rerun.prepare import read_parts,stage2_name
from sepsis_rerun.train import Windows, collate, make_model, set_seed,class_counts


def smoke(config_path, output):
    c=load_config(config_path)
    set_seed(c['seed'])
    torch.set_num_threads(2)
    root=Path(c['paths']['processed'])
    identity=json.loads((root/'manifest.json').read_text())
    result={'purpose':'implementation verification only; no scientific training or checkpoint',
            'dataset_id':identity['dataset_id'],'models':{}}
    rng=np.random.default_rng(c['seed'])
    stage1=None
    for kind in ['stage1','single_tft','lstm']:
        data=Windows(root,'train',kind)
        indices=rng.choice(len(data),size=min(32,len(data)),replace=False)
        x,cat,lengths,y,_=collate([data[int(j)] for j in indices])
        model=make_model(kind,data.info,c['training'])
        start=time.perf_counter()
        logits,latent=model(x,cat,lengths)
        positive,negative=class_counts(data)
        weights=torch.tensor(negative/positive,dtype=torch.float32)
        valid=torch.from_numpy(np.array(data.valid[indices]))
        loss=masked_weighted_bce(logits,y,valid,weights)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        result['models'][kind]={'rows':len(indices),'features':data.feature_count,
                               'logit_shape':list(logits.shape),'latent_shape':list(latent.shape),
                               'loss_finite':True,'backward_pass':True,
                               'seconds':time.perf_counter()-start}
        if kind=='stage1':stage1=model
    # Check refreshed per-bin alignment and the frozen Stage 1 -> Stage 2 path.
    events=next(read_parts(root,stage2_name(c),'train')).iloc[:32].copy()
    data=Windows(root,'train','stage1')
    meta=pd.read_parquet(root/'arrays/train/meta.parquet',columns=['stay_id','prediction_time','row_index'])
    needed=set(events.stay_id)
    meta=meta[meta.stay_id.isin(needed)]
    indices=[]
    for row in events.itertuples(index=False):
        group=meta[meta.stay_id==row.stay_id]
        times=group.prediction_time.to_numpy(dtype='datetime64[ns]')
        position=np.searchsorted(times,np.datetime64(row.prediction_time),side='right')-1
        assert position>=0
        selected=group.iloc[position]
        assert selected.prediction_time<=row.prediction_time
        if c['features'].get('stage2_sampling')=='grid':assert selected.prediction_time==row.prediction_time
        indices.append(int(selected.row_index))
    x,cat,lengths,_,_=collate([data[j] for j in indices])
    stage1.eval()
    stage1.zero_grad(set_to_none=True)
    for parameter in stage1.parameters():parameter.requires_grad_(False)
    with torch.no_grad():_,latent=stage1(x,cat,lengths)
    stats=json.loads((root/'normalization.json').read_text())
    labs=torch.from_numpy(normalize(events,LABS+[v+'_missing' for v in LABS],stats))
    y=torch.from_numpy(events[[f'y_{h}' for h in c['features']['horizons_hours']]].to_numpy(dtype='float32'))
    model=LabRefinement(latent.shape[1],labs.shape[1],y.shape[1],c['training'])
    logits=model(latent,labs)
    valid=torch.from_numpy(events[[f'valid_{h}' for h in c['features']['horizons_hours']]].to_numpy(dtype=bool))
    loss=masked_weighted_bce(logits,y,valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad is None for p in stage1.parameters())
    result['models']['stage2']={'rows':len(events),'lab_features':labs.shape[1],
                              'logit_shape':list(logits.shape),'loss_finite':True,
                              'backward_pass':True,'stage1_frozen':True,'as_of_alignment':True}
    write_json(output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/rerun.yaml')
    parser.add_argument('--output',default='artifacts/real_data_cpu_smoke_known_onset.json')
    args=parser.parse_args()
    smoke(args.config,args.output)
