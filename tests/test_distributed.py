import json
import os
import pickle
from pathlib import Path
import numpy as np
import pytest
import torch
from sepsis_rerun.distributed import GlobalBatches,Rows


@pytest.mark.parametrize('n,batch,world',[(17,8,2),(1,8,2),(19,7,3),(24,8,2)])
def test_global_batches_cover_every_row_once(n,batch,world):
    samplers=[list(GlobalBatches(n,batch,rank,world,42)) for rank in range(world)]
    assert len({len(s) for s in samplers})==1
    rows=[i for sampler in samplers for part in sampler for i in part if i>=0]
    assert sorted(rows)==list(range(n))
    for parts in zip(*samplers):assert sum(i>=0 for part in parts for i in part)<=batch
    a=GlobalBatches(n,batch,0,world,42);a.epoch=2
    assert list(a)==list(a)


def test_spawned_worker_reopens_memmaps(tmp_path):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    from sepsis_rerun.train import Windows
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    ds=Windows(c['paths']['processed'],'train','lstm');rows=Rows(ds,np.array([0,1]))
    state=rows.__getstate__()
    assert 'dataset' not in state
    copy=pickle.loads(pickle.dumps(rows))
    assert isinstance(copy.dataset.x,np.memmap)
    np.testing.assert_array_equal(rows[0][0][0],copy[0][0][0])
    assert not copy[-1][1].any()


def gradient_worker(rank,port,output):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from sepsis_rerun.distributed import global_loss
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+str(port),rank=rank,world_size=2,timeout=__import__('datetime').timedelta(seconds=45))
    try:
        model=torch.nn.Linear(2,2,bias=False)
        with torch.no_grad():model.weight.fill_(.2)
        ddp=DistributedDataParallel(model)
        x=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
        y=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
        valid=torch.tensor([[True,False],[True,True],[False,True]])
        ids=[0] if rank==0 else [1,2]
        loss,value=global_loss(ddp(x[ids]),y[ids],valid[ids],torch.tensor([2.,3.]))
        loss.backward()
        if rank==0:torch.save({'gradient':model.weight.grad,'loss':value},output)
    finally:dist.destroy_process_group()


def workflow_worker(rank,port,c):
    import torch.distributed as dist
    import sepsis_rerun.distributed as runner
    from sepsis_rerun.train import set_seed
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+str(port),rank=rank,world_size=2,timeout=__import__('datetime').timedelta(seconds=45))
    try:
        clock=[0.];original=runner.score
        runner.time.perf_counter=lambda:clock[0]
        def score(*a,**kw):
            value=original(*a,**kw);clock[0]+=10.;return value
        runner.score=score
        set_seed(c['seed'])
        run=runner.train(c,'lstm','ddp',torch.device('cpu'),time_limit_seconds=15)
        assert (run/'epoch_001.pt').exists() and not (run/'epoch_002.pt').exists()
        assert not (run/'selection.json').exists()
        set_seed(c['seed'])
        runner.train(c,'lstm','ddp',torch.device('cpu'))
        assert (run/'epoch_002.pt').exists() and (run/'thresholds.json').exists()
        state=torch.load(run/'last.pt',weights_only=False)
        assert len(state['rng_by_rank'])==2
        assert all(not k.startswith('module.') for k in state['state_dict'])
        assert json.loads((run/'session_progress.json').read_text())['status']=='complete'
        set_seed(c['seed'])
        continuous=runner.train(c,'lstm','continuous',torch.device('cpu'))
        other=torch.load(continuous/'last.pt',weights_only=False)
        for key,value in state['state_dict'].items():torch.testing.assert_close(value,other['state_dict'][key],rtol=0,atol=0)
    finally:dist.destroy_process_group()


def test_distributed_gradient_matches_global_masked_loss(tmp_path):
    from sepsis_rerun.models import masked_weighted_bce
    output=tmp_path/'gradient.pt'
    torch.multiprocessing.spawn(gradient_worker,args=(str(tmp_path/'gradient_rendezvous'),str(output)),nprocs=2,join=True)
    model=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():model.weight.fill_(.2)
    x=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
    y=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
    valid=torch.tensor([[True,False],[True,True],[False,True]])
    loss=masked_weighted_bce(model(x),y,valid,torch.tensor([2.,3.]));loss.backward()
    state=torch.load(output,weights_only=False)
    torch.testing.assert_close(state['gradient'],model.weight.grad)
    torch.testing.assert_close(state['loss'],loss.detach())


def test_distributed_training_pause_resume_and_checkpoint(tmp_path):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    c=config(tmp_path);c['training'].update(epochs=2,num_workers=1,batch_size=8,strategy='ddp',accelerator='cpu',dropout=.1)
    synthetic_raw(c);prepare(c);pack(c)
    torch.multiprocessing.spawn(workflow_worker,args=(str(tmp_path/'workflow_rendezvous'),c),nprocs=2,join=True)
    from sepsis_rerun.train import Windows,make_model,validation_score,collate
    ds=Windows(c['paths']['processed'],'validation','lstm')
    state=torch.load(Path(c['paths']['runs'])/'ddp/last.pt',weights_only=False)
    model=make_model('lstm',ds.info,c['training']);model.load_state_dict(state['state_dict'])
    data=torch.utils.data.DataLoader(ds,batch_size=8,collate_fn=collate)
    reference=validation_score(model,data,'lstm',torch.device('cpu'),ds.valid)
    assert state['validation_balanced_bce']==pytest.approx(reference,abs=1e-7)


def heads_worker(rank,rendezvous,c):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from sepsis_rerun.distributed import Head,global_loss
    from sepsis_rerun.train import Windows,collate,make_model
    from sepsis_rerun.models import LabRefinement
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,timeout=__import__('datetime').timedelta(seconds=45))
    try:
        for kind in ['stage1','single_tft','lstm','stage2']:
            if kind=='stage2':
                raw=LabRefinement(c['training']['hidden_size'],12,9,c['training'])
                args=[torch.randn(4,c['training']['hidden_size']),torch.randn(4,12)]
                y=torch.randint(2,(4,9)).float()
            else:
                ds=Windows(c['paths']['processed'],'train',kind)
                x,cat,lengths,y,_=collate([ds[i] for i in range(rank*4,rank*4+4)])
                args=[x,cat,lengths];raw=make_model(kind,ds.info,c['training'])
            ddp=DistributedDataParallel(Head(raw,kind),find_unused_parameters=True)
            optimizer=torch.optim.Adam(raw.parameters(),lr=.001)
            for _ in range(2):
                logits=ddp(*args)
                loss,_=global_loss(logits,y,torch.ones_like(y,dtype=torch.bool),torch.ones(9))
                optimizer.zero_grad();loss.backward()
                assert torch.isfinite(loss)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in raw.parameters())
                optimizer.step()
            del ddp
        import importlib.util
        spec=importlib.util.spec_from_file_location('ddp_cli',str(Path('scripts/train_distributed.py').resolve()))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        os.chdir(Path(c['paths']['runs']).parent)
        module.check(c,torch.device('cpu'),'cpu-ddp')
    finally:dist.destroy_process_group()


def test_all_four_heads_two_distributed_updates(tmp_path):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    torch.multiprocessing.spawn(heads_worker,args=(str(tmp_path/'heads_rendezvous'),c),nprocs=2,join=True)


def policy_worker(rank,rendezvous,c):
    import torch.distributed as dist
    import sepsis_rerun.distributed as runner
    from sepsis_rerun.train import set_seed
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,timeout=__import__('datetime').timedelta(seconds=45))
    try:
        original=runner.score;calls=[0]
        def worsening(*args,**kwargs):
            original(*args,**kwargs);value=.5+.1*calls[0];calls[0]+=1;return value
        runner.score=worsening;set_seed(c['seed'])
        run=runner.train(c,'lstm','policy-lstm-main',torch.device('cpu'))
        assert (run/'epoch_002.pt').exists() and not (run/'epoch_003.pt').exists()
        marker=run.parent/'policy-lstm-search.json'
        if rank==0:marker.write_text(json.dumps({'selected_run':run.name}))
        dist.barrier()
        runner.train(c,'lstm',run.name,torch.device('cpu'),time_limit_seconds=0,early_stopping=False)
        assert not (run/'selection.json').exists() and not marker.exists()
        assert json.loads((run/'session_progress.json').read_text())['status']=='partial'
        runner.train(c,'lstm',run.name,torch.device('cpu'),early_stopping=False)
        assert (run/'epoch_003.pt').exists()
        selection=json.loads((run/'selection.json').read_text())
        assert selection['completed_epochs']==3 and not selection['early_stopping']
        assert selection['best_epoch']==0
        assert torch.load(run/'best.pt',weights_only=False)['epoch']==0
        policies=[json.loads(s) for s in (run/'stopping_policy.jsonl').read_text().splitlines()]
        assert [s['early_stopping'] for s in policies]==[True,False,False]
    finally:dist.destroy_process_group()


def test_disable_early_stop_extends_existing_run_and_keeps_best_checkpoint(tmp_path):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    c=config(tmp_path);c['training'].update(epochs=3,patience=1,num_workers=0,batch_size=128,strategy='ddp',accelerator='cpu')
    synthetic_raw(c);prepare(c);pack(c)
    torch.multiprocessing.spawn(policy_worker,args=(str(tmp_path/'policy_rendezvous'),c),nprocs=2,join=True)
