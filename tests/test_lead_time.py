import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sepsis_rerun.common import file_hash
from sepsis_rerun.lead_time import supervision, positive_weights, configure_lead_time


def test_boundaries_masks_and_negative_discharge():
    t = pd.Timestamp('2020-01-01')
    delta = [0.01, .5, 1, 1.01, 2, 2.01, 10, 10.01, 12, 12.01]
    frame = pd.DataFrame({'stay_id': range(len(delta)), 'positive': 1,
                          'prediction_time': t, 'onset_time': [t+pd.Timedelta(hours=h) for h in delta],
                          'outtime': t+pd.Timedelta(hours=20)})
    y, valid = supervision(frame, [1, 2, 10, 12])
    assert y.argmax(1).tolist()[:-1] == [0,0,0,1,1,2,2,3,3]
    assert not valid[-1].any()
    np.testing.assert_array_equal(y.astype(bool), valid)
    neg = frame.iloc[:3].copy(); neg['positive']=0; neg['onset_time']=pd.NaT
    neg['outtime']=[t+pd.Timedelta(hours=h) for h in [.99,1,2]]
    y, valid = supervision(neg,[1,2])
    assert not y.any() and valid.tolist()==[[False,False],[True,False],[True,True]]
    with pytest.raises(ValueError,match='zero overlap'):supervision(frame,[1,2],1)
    frame.loc[0,'onset_time']=t
    with pytest.raises(ValueError,match='precede'):supervision(frame,[1,2])


def prepared(tmp_path):
    from test_pipeline import config, synthetic_raw
    from sepsis_rerun.prepare import prepare, preflight
    from sepsis_rerun.arrays import pack
    c=config(tmp_path);synthetic_raw(c)
    path=Path(c['paths']['raw'])/'cohort.parquet'
    cohort=pd.read_parquet(path)
    cohort.loc[cohort.positive.eq(1),'onset_time']=pd.Timestamp('2020-01-01 20:00')
    cohort.to_parquet(path,index=False)
    manifest_path=Path(c['paths']['raw'])/'manifest.json'
    raw=json.loads(manifest_path.read_text());raw['tables']['cohort']['sha256']=file_hash(path)
    manifest_path.write_text(json.dumps(raw))
    prepare(c);pack(c);preflight(c)
    return c


def test_generation_weights_projection_and_stage2(tmp_path,monkeypatch):
    from sepsis_rerun.train import Windows, class_counts
    from sepsis_rerun.horizons import configure_horizons
    c=prepared(tmp_path);source=Path(c['paths']['processed'])
    old=file_hash(source/'arrays/train/y.npy')
    load=np.load
    def guard(path,*args,**kwargs):
        assert 'test' not in Path(path).parts,'Preparation accessed held-out arrays'
        return load(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',guard);monkeypatch.chdir(tmp_path)
    new,_=configure_lead_time(c);root=Path(new['paths']['processed'])
    assert not (root/'arrays/test').exists() and file_hash(source/'arrays/train/y.npy')==old
    ds=Windows(root,'train','stage1');meta=pd.read_parquet(root/'arrays/train/meta.parquet')
    assert not ((ds.y==0)&ds.valid)[meta.positive.eq(1)].any()
    assert ds.valid[meta.positive.eq(1)].sum(1).max()==1
    for name in ['x.npy','cat.npy','stay_start.npy']:
        assert (root/'arrays/train'/name).resolve()==(source/'arrays/train'/name).resolve()
    pos,neg=class_counts(ds)
    assert np.allclose(pos,[meta.loc[(ds.y[:,j]==1)&ds.valid[:,j],'stay_id'].nunique() for j in range(9)])
    assert ds.sample_weights.min()<1 and (neg>0).all()
    import pickle
    from sepsis_rerun.distributed import Rows
    p=int(np.flatnonzero(meta.positive.eq(1).to_numpy())[0])
    rows=Rows(ds,np.array([p]))
    reopened=pickle.loads(pickle.dumps(rows))
    np.testing.assert_array_equal(rows[0][1],reopened[0][1])
    assert isinstance(reopened.dataset.sample_weights,np.memmap)
    events=pd.read_parquet(root/'stage2_inputs/train/events.parquet')
    indices=np.load(root/'stage2_inputs/train/indices.npy')
    assert np.array_equal(meta.iloc[indices].prediction_time.to_numpy(),events.prediction_time.to_numpy())
    assert (events.prediction_time>=events.first_lab_available_time).all()
    assert (events.prediction_time>events.first_lab_available_time).any()
    configure_lead_time(c)  # Verified reuse.
    projected,_=configure_horizons(new,[6])
    pds=Windows(projected['paths']['processed'],'train','stage1')
    assert pds.info['lead_time_edges_hours']==[1,2,3,4,5,6,8,10,12]
    np.testing.assert_array_equal(pds.y[:,0],ds.y[:,5])
    np.testing.assert_array_equal(pds.valid[:,0],ds.valid[:,5])
    np.testing.assert_allclose(class_counts(pds)[0],pos[[5]])
    assert np.load(Path(projected['paths']['processed'])/'stage2_inputs/train/y.npy').shape[1]==1
    path=root/'arrays/train/sample_weights.npy';weights=np.load(path).copy();weights[0]*=.5;np.save(path,weights)
    with pytest.raises(ValueError,match='checksum mismatch'):configure_lead_time(c)


def test_weighted_local_training_validation_and_stage2_cache(tmp_path,monkeypatch):
    from sepsis_rerun.train import train,Windows,Events,class_counts,load_checkpoint,cache_latents
    from sepsis_rerun.validation_review import review
    c=prepared(tmp_path);monkeypatch.chdir(tmp_path);c,_=configure_lead_time(c)
    torch.set_num_threads(2)
    run=train(c,'stage1','specialists')
    state=load_checkpoint(run/'best.pt','cpu');ds=Windows(c['paths']['processed'],'train','stage1')
    pos,neg=class_counts(ds)
    assert state['metadata']['pos_weight']==(neg/pos).tolist()
    summary=review([run/'best.pt'],tmp_path/'review',device='cpu',batch_size=128)
    assert summary.validation_bce_difference_from_recorded.abs().max()<1e-6
    cache=tmp_path/'cache';cache_latents(c,run/'best.pt',cache)
    assert not (cache/'test').exists()
    events=Events(c['paths']['processed'],cache,'train')
    assert events.sample_weights is not None
    stage2=train(c,'stage2','specialists-stage2',cache)
    assert (stage2/'epoch_001.pt').exists()


def weighted_gradient_worker(rank,rendezvous,output):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from sepsis_rerun.distributed import global_loss
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,
                            timeout=__import__('datetime').timedelta(seconds=45))
    try:
        model=torch.nn.Linear(2,2,bias=False)
        with torch.no_grad():model.weight.fill_(.2)
        ddp=DistributedDataParallel(model)
        x=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
        y=torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
        valid=torch.tensor([[.5,0.],[.5,1.],[1.,1.]])
        rows=[0] if rank==0 else [1,2]
        loss,value=global_loss(ddp(x[rows]),y[rows],valid[rows],torch.tensor([2.,3.]))
        loss.backward()
        if rank==0:torch.save({'gradient':model.weight.grad,'loss':value},output)
    finally:dist.destroy_process_group()


def test_weighted_ddp_gradient_matches_single_process(tmp_path):
    from sepsis_rerun.models import masked_weighted_bce
    output=tmp_path/'gradient.pt'
    torch.multiprocessing.spawn(weighted_gradient_worker,args=(str(tmp_path/'rendezvous'),str(output)),nprocs=2,join=True)
    model=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():model.weight.fill_(.2)
    x=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
    y=torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
    valid=torch.tensor([[.5,0.],[.5,1.],[1.,1.]])
    loss=masked_weighted_bce(model(x),y,valid,torch.tensor([2.,3.]));loss.backward()
    result=torch.load(output,weights_only=False)
    torch.testing.assert_close(result['gradient'],model.weight.grad)
    torch.testing.assert_close(result['loss'],loss.detach())


def weighted_training_worker(rank,rendezvous,c):
    import torch.distributed as dist
    from sepsis_rerun.distributed import train
    from sepsis_rerun.train import set_seed
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,
                            timeout=__import__('datetime').timedelta(seconds=45))
    try:
        set_seed(c['seed'])
        train(c,'lstm','weighted-ddp',torch.device('cpu'),early_stopping=False)
    finally:dist.destroy_process_group()


def test_weighted_ddp_training_with_spawned_workers(tmp_path,monkeypatch):
    from sepsis_rerun.train import Windows,make_model,validation_score,collate
    project=Path.cwd();c=prepared(tmp_path);monkeypatch.chdir(tmp_path)
    c,_=configure_lead_time(c);c['paths']['processed']=str(Path(c['paths']['processed']).resolve())
    c['training'].update(epochs=2,num_workers=1,batch_size=128,distributed_world_size=2,strategy='ddp')
    monkeypatch.chdir(project)
    torch.multiprocessing.spawn(weighted_training_worker,args=(str(tmp_path/'training_rendezvous'),c),nprocs=2,join=True)
    state=torch.load(Path(c['paths']['runs'])/'weighted-ddp/last.pt',weights_only=False)
    assert 'per-stay positive weighting' in state['metadata']['criterion']
    ds=Windows(c['paths']['processed'],'validation','lstm')
    model=make_model('lstm',ds.info,c['training']);model.load_state_dict(state['state_dict'])
    loader=torch.utils.data.DataLoader(ds,batch_size=128,collate_fn=collate)
    reference=validation_score(model,loader,'lstm',torch.device('cpu'),ds.valid,ds.sample_weights)
    assert state['validation_balanced_bce']==pytest.approx(reference,abs=1e-6)
