import torch
from types import MethodType
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.data.encoders import TorchNormalizer
from pytorch_forecasting.metrics import MultiHorizonMetric
from pytorch_forecasting.models.nn.rnn import LSTM as ForecastingLSTM
from pytorch_forecasting.utils import create_mask
from .common import STATIC_CATS, SOURCE_CATS


class BinaryIdentity(MultiHorizonMetric):
    """Identity logit transformation; actual train/selection losses are in the runner."""
    def loss(self,y_pred,target):
        return F.binary_cross_entropy_with_logits(y_pred.squeeze(-1),target,reduction='none')
    def to_prediction(self,y_pred):return y_pred.squeeze(-1)


def full_history_rnn(self,x,hx=None,lengths=None,enforce_sorted=True):
    """Full histories need no packing; avoid packed-RNN failures on Apple MPS."""
    if lengths is not None and bool((lengths==x.size(1)).all()):
        lengths=None
    return ForecastingLSTM.forward(self,x,hx=hx,lengths=lengths,enforce_sorted=enforce_sorted)


def contiguous_mps_inputs(module,args):
    """Materialize expanded TFT contexts before Apple's linear kernels read them."""
    return tuple(x.contiguous() if isinstance(x,torch.Tensor) and x.device.type=='mps' and not x.is_contiguous() else x for x in args)


class DeviceAwareTFT(TemporalFusionTransformer):
    def get_attention_mask(self,encoder_lengths,decoder_lengths):
        """Use input device: nested Lightning modules can report a stale CPU device."""
        n=int(decoder_lengths.max())
        if self.hparams.causal_attention:
            steps=torch.arange(n,device=encoder_lengths.device)
            decoder_mask=(steps[None,:]>=steps[:,None]).unsqueeze(0).expand(len(encoder_lengths),-1,-1)
        else:
            decoder_mask=create_mask(n,decoder_lengths).unsqueeze(1).expand(-1,n,-1)
        encoder_mask=create_mask(int(encoder_lengths.max()),encoder_lengths).unsqueeze(1).expand(-1,n,-1)
        return torch.cat([encoder_mask,decoder_mask],dim=2)


class TFTClassifier(nn.Module):
    """TFT backbone with one current-time decoder step and nine binary output heads.

    Encoder covers the configured available grid history ending at t. Decoder repeats the
    already available current-time covariates; it never receives a future bin.
    Explicit windows give exactly one prediction per history-eligible bin,
    without TimeSeriesDataSet's variable-length duplicate windows.
    """
    def __init__(self,features,categories,n_horizons,hp):
        super().__init__()
        dynamic=[x for x in features if x!='age']
        self.features=features
        self.tft=DeviceAwareTFT(
            hidden_size=hp['hidden_size'],attention_head_size=hp['attention_heads'],
            hidden_continuous_size=hp['hidden_continuous_size'],dropout=hp['dropout'],
            output_size=n_horizons,max_encoder_length=hp.get('max_encoder_length',12),
            static_reals=['age'],static_categoricals=STATIC_CATS,
            x_reals=features,x_categoricals=STATIC_CATS+[x for x in SOURCE_CATS if x in categories],
            time_varying_reals_encoder=dynamic,time_varying_reals_decoder=dynamic,
            time_varying_categoricals_encoder=[x for x in SOURCE_CATS if x in categories],
            time_varying_categoricals_decoder=[x for x in SOURCE_CATS if x in categories],
            embedding_sizes={col:(len(categories[col])+1,min(8,len(categories[col])+1)) for col in categories},
            loss=BinaryIdentity(),output_transformer=TorchNormalizer(method='identity'),
            logging_metrics=nn.ModuleList(),log_interval=-1)
        self._latent=None
        for rnn in [self.tft.lstm_encoder,self.tft.lstm_decoder]:
            rnn.forward=MethodType(full_history_rnn,rnn)
        for module in self.tft.modules():
            if isinstance(module,nn.Linear):
                module.register_forward_pre_hook(contiguous_mps_inputs)
        self.tft.pre_output_gate_norm.register_forward_hook(self._capture)
    def _capture(self,module,args,result):self._latent=result[:,0,:]
    def forward(self,x,cat,lengths):
        b=x.shape[0];idx=torch.arange(b,device=x.device)
        current=x[idx,lengths-1][:,None,:]
        current_cat=cat[idx,lengths-1][:,None,:]
        out=self.tft({'encoder_cont':x,'encoder_cat':cat,'decoder_cont':current,
                      'decoder_cat':current_cat,'encoder_lengths':lengths,
                      'decoder_lengths':torch.ones(b,dtype=torch.long,device=x.device),
                      'target_scale':torch.stack([torch.zeros(b,device=x.device),torch.ones(b,device=x.device)],dim=1)})
        return out.prediction[:,0,:],self._latent


class LSTMClassifier(nn.Module):
    def __init__(self,features,categories,n_horizons,hp):
        super().__init__()
        cat_cols=STATIC_CATS+[x for x in SOURCE_CATS if x in categories]
        self.embeddings=nn.ModuleList([nn.Embedding(len(categories[col])+1,8) for col in cat_cols])
        self.lstm=nn.LSTM(len(features)+8*len(cat_cols),hp['hidden_size'],batch_first=True)
        self.head=nn.Sequential(nn.Dropout(hp['dropout']),nn.Linear(hp['hidden_size'],n_horizons))
    def forward(self,x,cat,lengths):
        z=torch.cat([x]+[emb(cat[:,:,j]) for j,emb in enumerate(self.embeddings)],dim=-1)
        sequence=z if bool((lengths==z.size(1)).all()) else pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,(h,_)=self.lstm(sequence)
        latent=h[-1]
        return self.head(latent),latent


class LabRefinement(nn.Module):
    def __init__(self,latent_size,lab_size,n_horizons,hp):
        super().__init__()
        hidden=hp['hidden_size']
        self.lab_encoder=nn.Sequential(nn.Linear(lab_size,32),nn.ReLU(),nn.Dropout(hp['dropout']))
        self.refinement=nn.Sequential(nn.Linear(latent_size+32,hidden),nn.ReLU(),nn.Dropout(hp['dropout']),nn.Linear(hidden,n_horizons))
    def forward(self,latent,labs):
        return self.refinement(torch.cat([latent,self.lab_encoder(labs)],dim=-1))


def balanced_bce(logits,targets,valid=None):
    loss=F.binary_cross_entropy_with_logits(logits,targets,reduction='none')
    valid=torch.ones_like(targets) if valid is None else valid.to(targets.dtype)
    pos=(targets*valid).sum(0);neg=((1-targets)*valid).sum(0)
    if ((pos==0)|(neg==0)).any():raise ValueError('Balanced validation BCE requires both classes at every horizon')
    return (((loss*targets*valid).sum(0)/pos+(loss*(1-targets)*valid).sum(0)/neg)/2).mean()


def masked_weighted_bce(logits,targets,valid,pos_weight=None):
    loss=F.binary_cross_entropy_with_logits(logits,targets,pos_weight=pos_weight,reduction='none')
    valid=valid.to(loss.dtype)
    counts=valid.sum(0);active=counts>0
    if not active.any():return loss.sum()*0
    return ((loss*valid).sum(0)[active]/counts[active]).mean()
