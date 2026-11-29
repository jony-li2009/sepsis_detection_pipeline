import copy
import json
from types import MethodType,SimpleNamespace
import numpy as np
import pytest
import torch
from sepsis_rerun.models import full_history_rnn,DeviceAwareTFT
from sepsis_rerun.train import device_for
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.models.nn.rnn import LSTM


def test_cuda_checkpoint_rng_returns_to_cpu(monkeypatch):
    import random
    from sepsis_rerun.train import restore_rng_state
    cpu=torch.get_rng_state()
    class MappedGpuState:
        def cpu(self):return cpu
    recorded=[]
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',lambda states:recorded.extend(states))
    last={'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
          'torch_rng':MappedGpuState(),'cuda_rng':[MappedGpuState()]}
    restore_rng_state(last,torch.device('cuda'))
    assert len(recorded)==1 and recorded[0].device.type=='cpu'
    torch.testing.assert_close(recorded[0],cpu)


def test_interrupted_checkpoint_keeps_previous_file(tmp_path,monkeypatch):
    from sepsis_rerun.train import save_checkpoint,load_checkpoint
    path=tmp_path/'last.pt'
    save_checkpoint({'epoch':0},path)
    original=torch.save
    def interrupted(state,target):
        target.write_bytes(b'incomplete')
        raise InterruptedError('simulated serialization interruption')
    monkeypatch.setattr(torch,'save',interrupted)
    with pytest.raises(InterruptedError):save_checkpoint({'epoch':1},path)
    assert load_checkpoint(path,'cpu')['epoch']==0
    monkeypatch.setattr(torch,'save',original)
    save_checkpoint({'epoch':1},path)
    assert load_checkpoint(path,'cpu')['epoch']==1
    assert not path.with_suffix('.pt.tmp').exists()


def test_every_epoch_retained_when_validation_worsens(tmp_path,monkeypatch):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    import sepsis_rerun.train as runner
    torch.set_num_threads(2)
    c=config(tmp_path);c['training']['epochs']=2
    synthetic_raw(c);prepare(c);pack(c)
    scores=iter([.4,.6])
    monkeypatch.setattr(runner,'validation_score',lambda *args,**kwargs:next(scores))
    run=runner.train(c,'lstm','retained-epochs')
    first=runner.load_checkpoint(run/'epoch_001.pt','cpu')
    second=runner.load_checkpoint(run/'epoch_002.pt','cpu')
    assert first['epoch']==0 and second['epoch']==1
    assert first['validation_balanced_bce']==.4 and second['validation_balanced_bce']==.6
    assert 'optimizer' in first and 'torch_rng' in first
    assert runner.load_checkpoint(run/'best.pt','cpu')['epoch']==0
    assert runner.load_checkpoint(run/'last.pt','cpu')['epoch']==1
    assert any(not torch.equal(first['state_dict'][k],second['state_dict'][k]) for k in first['state_dict'])
    np.testing.assert_allclose(runner.predict(c,run/'epoch_001.pt','validation'),
                               runner.predict(c,run/'best.pt','validation'))
    epochs=[json.loads(row) for row in (run/'epochs.jsonl').read_text().splitlines()]
    assert [e['checkpoint'] for e in epochs]==['epoch_001.pt','epoch_002.pt']


@pytest.mark.parametrize('cuda,mps,expected',[(True,True,'cuda'),(False,True,'mps'),(False,False,'cpu')])
def test_automatic_device(monkeypatch,cuda,mps,expected):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:cuda)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:mps)
    assert device_for({'training':{'accelerator':'auto'}}).type==expected


@pytest.mark.parametrize('device',['cuda','mps'])
def test_requested_unavailable_gpu(monkeypatch,device):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:False)
    with pytest.raises(ValueError):device_for({'training':{'accelerator':device}})


@pytest.mark.parametrize('lengths',[[4,4,4],[4,3,2]])
def test_dense_full_history_matches_packed_rnn(lengths):
    torch.manual_seed(7)
    reference=LSTM(3,5,batch_first=True)
    optimized=copy.deepcopy(reference)
    optimized.forward=MethodType(full_history_rnn,optimized)
    x=torch.randn(3,4,3);lens=torch.tensor(lengths)
    a,ah=reference(x,lengths=lens,enforce_sorted=False)
    b,bh=optimized(x,lengths=lens,enforce_sorted=False)
    for left,right in zip(ah,bh):torch.testing.assert_close(left,right)
    for i,n in enumerate(lengths):torch.testing.assert_close(a[i,:n],b[i,:n])
    sum(z.sum() for z in ah).backward();sum(z.sum() for z in bh).backward()
    for left,right in zip(reference.parameters(),optimized.parameters()):
        torch.testing.assert_close(left.grad,right.grad,atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('causal',[True,False])
def test_device_aware_mask_matches_official(causal):
    tft=SimpleNamespace(hparams=SimpleNamespace(causal_attention=causal),device=torch.device('cpu'))
    encoder=torch.tensor([12,9]);decoder=torch.tensor([3,2])
    torch.testing.assert_close(DeviceAwareTFT.get_attention_mask(tft,encoder,decoder),
                               TemporalFusionTransformer.get_attention_mask(tft,encoder,decoder))


@pytest.mark.parametrize('device',['cpu','mps'])
def test_local_checkpoint_and_cache_resume(tmp_path,monkeypatch,device):
    if device=='mps' and not torch.backends.mps.is_available():pytest.skip('MPS unavailable in this environment')
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    import sepsis_rerun.train as runner
    torch.set_num_threads(2)
    c=config(tmp_path);c['training']['accelerator']=device
    synthetic_raw(c);prepare(c);pack(c)
    original_forward=runner.forward_batch
    def interrupt_first_batch(*args,**kwargs):raise InterruptedError('simulated first-epoch interruption')
    monkeypatch.setattr(runner,'forward_batch',interrupt_first_batch)
    with pytest.raises(InterruptedError):runner.train(c,'stage1','local-stage1')
    assert not (tmp_path/'runs/local-stage1/last.pt').exists()
    monkeypatch.setattr(runner,'forward_batch',original_forward)
    run=runner.train(c,'stage1','local-stage1',resume=True)
    expected=runner.predict(c,run/'best.pt','validation')
    # Re-enter finalization from the last completed epoch, including device RNG restore.
    (run/'selection.json').unlink();(run/'thresholds.json').unlink()
    runner.train(c,'stage1','local-stage1',resume=True)
    np.testing.assert_allclose(expected,runner.predict(c,run/'best.pt','validation'),rtol=1e-5,atol=1e-6)
    cache=tmp_path/'cache';original_predict=runner.predict
    def interrupt_validation(*args,**kwargs):
        if args[2]=='validation':raise InterruptedError('simulated cache interruption')
        return original_predict(*args,**kwargs)
    monkeypatch.setattr(runner,'predict',interrupt_validation)
    with pytest.raises(InterruptedError):runner.cache_latents(c,run/'best.pt',cache)
    assert (cache/'train/complete.json').exists() and not (cache/'manifest.json').exists()
    monkeypatch.setattr(runner,'predict',original_predict)
    runner.cache_latents(c,run/'best.pt',cache)
    stage2=runner.train(c,'stage2','local-stage2',cache)
    assert np.isfinite(runner.predict(c,stage2/'best.pt','validation',cache)).all()
    assert json.loads((stage2/'run.json').read_text())['cache_id']
    # Completed runs are reused without executing optimization.
    assert runner.train(c,'stage2','local-stage2',cache,resume=True)==stage2
