import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sepsis_rerun.sampling import StayHeadPlan, head_mask, plan_hash, training_plan
from sepsis_rerun.distributed import GlobalBatches, Rows, loader


def test_one_draw_per_eligible_stay_head_and_positive_masks():
    stays=np.array([1,1,2,2,2,3,3,4]);positive=stays==1
    valid=np.array([[1,0],[0,1],[1,1],[1,0],[1,1],[1,0],[1,0],[1,1]],dtype=bool)
    sampler=StayHeadPlan(stays,positive,valid,[1,6],42)
    assert sampler.negative_counts.tolist()==[3,2]
    fingerprints=set()
    for epoch in range(12):
        plan=sampler.epoch(epoch);fingerprints.add(plan_hash(plan))
        np.testing.assert_array_equal(plan,sampler.epoch(epoch))
        rows=plan[:,0];mask=np.array([head_mask(bits,2) for bits in plan[:,1]])
        assert not (mask & ~valid[rows]).any()
        np.testing.assert_array_equal(mask[positive[rows]],valid[:2])
        for j in range(2):
            selected=rows[~positive[rows] & mask[:,j]]
            expected=np.unique(stays[~positive & valid[:,j]])
            np.testing.assert_array_equal(np.sort(stays[selected]),expected)
        assert len(rows)==len(np.unique(rows))
    assert len(fingerprints)>1
    # Stay 4 has only one row, so both selected heads must be combined.
    assert sampler.epoch(0)[sampler.epoch(0)[:,0]==7,1].item()==3


def test_ddp_partitions_selected_pairs_once_with_dummy_padding():
    plan=np.array([[4,1],[7,3],[9,2]],dtype=np.int64)
    samplers=[GlobalBatches(100,2,r,2,42) for r in range(2)]
    for s in samplers:s.set_plan(plan)
    batches=[list(s) for s in samplers]
    real=[item for rank in batches for batch in rank for item in batch if isinstance(item,tuple)]
    assert sorted(real)==[tuple(row) for row in plan]
    assert any(-1 in batch for rank in batches for batch in rank)


def specialist(tmp_path,monkeypatch):
    from test_lead_time import prepared
    from sepsis_rerun.lead_time import configure_lead_time
    c=prepared(tmp_path);monkeypatch.chdir(tmp_path)
    c,_=configure_lead_time(c);c['training']['negative_sampling']='per_stay_head'
    return c


def test_worker_masks_follow_epoch_with_persistent_workers(tmp_path,monkeypatch):
    from sepsis_rerun.train import Windows,loss_validity
    c=specialist(tmp_path,monkeypatch);c['training'].update(num_workers=1,batch_size=128)
    ds=Windows(c['paths']['processed'],'train','lstm');planner=training_plan(ds,c)
    candidate=np.flatnonzero(ds.valid.any(1))
    data,sampler=loader(ds,candidate,c,'lstm',0,1,True,planner.epoch(0))
    for epoch in range(2):
        plan=planner.epoch(epoch);sampler.set_plan(plan);sampler.epoch=epoch
        expected={int(i):loss_validity(ds,int(i))*head_mask(bits,9) for i,bits in plan}
        found={}
        for batch,mask in data:
            for row,m in zip(batch[-1].tolist(),mask.numpy()):
                assert row not in found
                np.testing.assert_array_equal(m,expected[row]);found[row]=m
        assert found.keys()==expected.keys()
    del data
    copied=pickle.loads(pickle.dumps(Rows(ds,candidate)))
    row,bits=planner.epoch(0)[0]
    np.testing.assert_array_equal(copied[(int(row),int(bits))][1],loss_validity(ds,row)*head_mask(bits,9))


def test_local_training_and_stage2_use_new_counts_keep_validation(tmp_path,monkeypatch):
    from sepsis_rerun.train import train,Windows,Events,class_counts,cache_latents
    c=specialist(tmp_path,monkeypatch);torch.set_num_threads(2)
    ds=Windows(c['paths']['processed'],'train','stage1');va=Windows(c['paths']['processed'],'validation','stage1')
    original=np.array(va.valid);pos,_=class_counts(ds)
    plan=training_plan(ds,c)
    run=train(c,'stage1','sampled')
    metadata=json.loads((run/'run.json').read_text())
    np.testing.assert_allclose(metadata['pos_weight'],plan.negative_counts/pos)
    np.testing.assert_array_equal(va.valid,original)
    epoch=json.loads((run/'epochs.jsonl').read_text().splitlines()[0])
    assert epoch['sampling_plan_sha256']==plan_hash(plan.epoch(0))
    cache=tmp_path/'cache';cache_latents(c,run/'best.pt',cache)
    stage2=Events(c['paths']['processed'],cache,'train');pos2,_=class_counts(stage2)
    plan2=training_plan(stage2,c)
    run2=train(c,'stage2','sampled-stage2',cache)
    np.testing.assert_allclose(json.loads((run2/'run.json').read_text())['pos_weight'],plan2.negative_counts/pos2)


def test_sampled_ddp_resume_matches_uninterrupted(tmp_path,monkeypatch):
    from test_distributed import workflow_worker
    c=specialist(tmp_path,monkeypatch)
    c['training'].update(epochs=2,num_workers=1,batch_size=128,strategy='ddp',accelerator='cpu',dropout=.1)
    torch.multiprocessing.spawn(workflow_worker,args=(str(tmp_path/'sampled_rendezvous'),c),nprocs=2,join=True)
    state=torch.load(Path(c['paths']['runs'])/'ddp/last.pt',weights_only=False)
    assert state['sampling']['negative_sampling']=='per_stay_head'
