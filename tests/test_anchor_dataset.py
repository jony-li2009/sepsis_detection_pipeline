import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from sepsis_rerun.common import file_hash, write_json
from sepsis_rerun.anchor_dataset import make_positive_histories, prepare_anchored
from sepsis_rerun.horizons import configure_horizons


def prepared_anchors(tmp_path):
    from test_pipeline import config, synthetic_raw
    from sepsis_rerun.prepare import prepare, preflight
    from sepsis_rerun.arrays import pack
    c=config(tmp_path); c['features']['horizons_hours']=[1,6]
    synthetic_raw(c); prepare(c); pack(c); preflight(c)
    source=Path(c['paths']['processed']); raw=Path(c['paths']['raw'])
    cohort=pd.read_parquet(source/'cohort.parquet')
    ids=cohort.loc[cohort['split'].isin(['train','validation']) & cohort.positive.eq(1),'stay_id']
    v=pd.read_parquet(raw/'vitals.parquet')
    v=v[v.stay_id.isin(ids)]
    events=v[['stay_id','variable','source_type']].copy()
    events['value']=v.last_val;events['charttime']=v.max_charttime;events['available_time']=v.max_available_time
    events=events.sort_values(['stay_id','charttime','variable']).reset_index(drop=True)
    export=tmp_path/'export';export.mkdir();events.to_parquet(export/'vitals.parquet',index=False)
    write_json(export/'manifest.json',{'sha256':file_hash(export/'vitals.parquet')})
    cache=tmp_path/'positive_cache'
    make_positive_histories(c,export,cache)
    return c,source,cache


def test_positive_anchors_replace_all_positive_stay_windows_and_keep_controls(tmp_path,monkeypatch):
    c,source,cache=prepared_anchors(tmp_path)
    load=np.load
    def guard(path,*args,**kwargs):
        assert 'test' not in Path(path).parts
        return load(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',guard)
    output=tmp_path/'anchored'
    prepare_anchored(source,cache,output)
    assert not (output/'arrays/test').exists()
    from sepsis_rerun.train import Windows,class_counts
    for split in ['train','validation']:
        ds=Windows(output,split,'stage1')
        meta=pd.read_parquet(output/'arrays'/split/'meta.parquet')
        pm=meta[meta.positive.eq(1)]
        assert not pm.duplicated(['stay_id','sample_horizon_hours']).any()
        assert ((pm.onset_time-pm.prediction_time).dt.total_seconds()==pm.sample_horizon_hours*3600).all()
        original=pd.read_parquet(source/'arrays'/split/'meta.parquet')
        valid=np.load(source/'arrays'/split/'valid.npy')
        keep=(original.positive.eq(0).to_numpy() & valid.any(1))
        actual=meta[meta.positive.eq(0)]
        pd.testing.assert_frame_equal(actual[['stay_id','prediction_time']].reset_index(drop=True),
                                      original.loc[keep,['stay_id','prediction_time']].reset_index(drop=True))
        assert np.array_equal(ds.valid[:len(actual)],valid[keep])
        pos,neg=class_counts(ds)
        assert pos.tolist()==[pm[pm.sample_horizon_hours.eq(h)].stay_id.nunique() for h in [1,6]]
        assert np.array_equal(neg,valid[keep].sum(0))
        for j in [0,len(actual),len(meta)-1]:
            x,cat,y,row=ds[j]
            assert x.shape==(12,ds.feature_count) and cat.shape[0]==12
            assert np.isfinite(x).all()
            if j>=len(actual):assert ds.valid[j].sum()==1
        assert (output/'arrays'/split/'x.npy').resolve()==(source/'arrays'/split/'x.npy').resolve()
    prepare_anchored(source,cache,output)
    c['paths']['processed']=str(output);monkeypatch.chdir(tmp_path)
    c,_=configure_horizons(c,[1])
    projected=Windows(c['paths']['processed'],'train','stage1')
    pos,neg=class_counts(projected)
    assert len(pos)==1 and pos[0]>0 and neg[0]>0
    assert projected.anchor_x is not None
    target=output/'arrays/train/anchor_x.npy'
    a=np.load(target).copy();a[0,0,0]+=1;np.save(target,a)
    with pytest.raises(ValueError,match='checksum mismatch'):prepare_anchored(source,cache,output)


def test_anchored_single_output_tft_uses_exact_histories_and_training_weights(tmp_path,monkeypatch):
    c,source,cache=prepared_anchors(tmp_path);output=tmp_path/'anchored'
    prepare_anchored(source,cache,output)
    c['paths']['processed']=str(output);monkeypatch.chdir(tmp_path)
    c,_=configure_horizons(c,[1])
    from sepsis_rerun.train import train,Windows,class_counts,predict
    torch.set_num_threads(2)
    run=train(c,'stage1','anchored-test')
    state=torch.load(run/'last.pt',weights_only=False)
    ds=Windows(c['paths']['processed'],'train','stage1');pos,neg=class_counts(ds)
    assert state['metadata']['pos_weight']==(neg/pos).tolist()
    assert state['metadata']['info']['positive_history_format']=='separate_windows'
    probabilities=predict(c,run/'best.pt','validation')
    assert probabilities.shape[1]==1 and np.isfinite(probabilities).all()


def test_anchored_ddp_reopens_both_history_sources(tmp_path,monkeypatch):
    from test_horizons import one_hour_ddp_worker
    c,source,cache=prepared_anchors(tmp_path);output=tmp_path/'anchored'
    prepare_anchored(source,cache,output)
    c['paths']['processed']=str(output);project=Path.cwd();monkeypatch.chdir(tmp_path)
    c,_=configure_horizons(c,[1]);c['paths']['processed']=str(Path(c['paths']['processed']).resolve())
    c['training'].update(num_workers=1,strategy='ddp',distributed_world_size=2)
    monkeypatch.chdir(project)
    torch.multiprocessing.spawn(one_hour_ddp_worker,args=(str(tmp_path/'anchor_ddp_rendezvous'),c),nprocs=2,join=True)
    state=torch.load(Path(c['paths']['runs'])/'one-hour-ddp/last.pt',weights_only=False)
    from sepsis_rerun.train import Windows,make_model,validation_score,collate
    ds=Windows(c['paths']['processed'],'validation','stage1')
    model=make_model('stage1',ds.info,c['training']);model.load_state_dict(state['state_dict'])
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,np.flatnonzero(ds.valid.any(1))),
                                     batch_size=c['training']['batch_size'],collate_fn=collate)
    value=validation_score(model,loader,'stage1',torch.device('cpu'),ds.valid)
    assert state['validation_balanced_bce']==pytest.approx(value,abs=1e-6)
