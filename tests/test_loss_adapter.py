"""Check the actual TFT forward/backward path uses the runner's class weighting."""
import torch
from sepsis_rerun.common import STATIC_CATS
from sepsis_rerun.models import BinaryIdentity,TFTClassifier,masked_weighted_bce


def test_tft_internal_loss_is_not_called_and_external_weights_reach_gradients(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('TFT internal loss was called')
    monkeypatch.setattr(BinaryIdentity,'loss',forbidden)
    hp={'hidden_size':8,'attention_heads':2,'hidden_continuous_size':4,'dropout':0.,'max_encoder_length':12}
    model=TFTClassifier(['age','heart_rate_mean_val'],{c:['a','b'] for c in STATIC_CATS},2,hp)
    x=torch.randn(4,12,2);cat=torch.zeros(4,12,len(STATIC_CATS),dtype=torch.long)
    logits,_=model(x,cat,torch.full((4,),12,dtype=torch.long))
    y=torch.tensor([[1.,1.],[0.,1.],[0.,0.],[0.,0.]])
    valid=torch.tensor([[True,True],[True,True],[True,False],[False,True]])
    weights=torch.tensor([3.,7.])
    weighted=masked_weighted_bce(logits,y,valid,weights)
    plain=masked_weighted_bce(logits,y,valid,torch.ones(2))
    weighted_gradient=torch.autograd.grad(weighted,logits,retain_graph=True)[0]
    plain_gradient=torch.autograd.grad(plain,logits,retain_graph=True)[0]
    positive=(y==1)&valid;negative=(y==0)&valid
    torch.testing.assert_close(weighted_gradient[positive],(plain_gradient*weights)[positive])
    torch.testing.assert_close(weighted_gradient[negative],plain_gradient[negative])
    assert not weighted_gradient[~valid].any()
    weighted.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
