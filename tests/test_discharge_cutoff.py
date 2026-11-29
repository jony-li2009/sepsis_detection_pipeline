import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sepsis_run.common import horizon_validity,targets
from sepsis_run.models import masked_weighted_bce, balanced_bce
from sepsis_run.evaluate import select_thresholds, metrics, clinical_metrics
from sepsis_run.prepare import prepare
from sepsis_run.arrays import pack
from sepsis_run.train import Windows, class_counts, validation_score
from test_pipeline import config, synthetic_raw


def test_discharge_boundary_applies_to_positive_and_negative_targets():
    f=pd.DataFrame({'prediction_time':pd.to_datetime(['2020-01-01 08:00']*2),
                    'outtime':pd.to_datetime(['2020-01-01 10:00']*2),
                    'onset_time':pd.to_datetime(['2020-01-01 09:00',None]),'positive':[1,0]})
    assert horizon_validity(f,[1,2,3,12],'icu_discharge').tolist()==[[True,True,False,False]]*2
    with pytest.raises(ValueError,match='outtime'):
        horizon_validity(f.drop(columns='outtime'),[1],'icu_discharge')


def test_rolling_positive_windows_keep_known_onset_without_discharge_filter():
    f=pd.DataFrame({'prediction_time':pd.to_datetime(['2020-01-01 11:00','2020-01-01 12:00','2020-01-01 17:30','2020-01-01 17:30']),
                    'onset_time':pd.to_datetime(['2020-01-01 18:00']*3+[None]),
                    'outtime':pd.to_datetime(['2020-01-01 19:00']*4),'positive':[1,1,1,0]})
    valid=horizon_validity(f,[1,6,12],'negative_stays_discharge')
    assert valid.tolist()==[[True,True,True]]*3+[[True,False,False]]
    assert targets(f,[1,6,12]).tolist()==[[0,0,1],[0,1,1],[1,1,1],[0,0,0]]
    # A negative label early in a positive stay remains observed and eligible.
    assert valid[0,1] and targets(f,[6])[0,0]==0
    bad=f.iloc[:1].copy();bad['prediction_time']=bad.onset_time
    with pytest.raises(ValueError,match='strictly after'):
        horizon_validity(bad,[1],'negative_stays_discharge')


def test_cutoff_cells_have_zero_loss_gradient_and_no_class_weight():
    logits=torch.tensor([[1.,20.],[-1.,-20.],[8.,8.]],requires_grad=True)
    y=torch.tensor([[1.,0.],[0.,1.],[0.,1.]])
    valid=torch.tensor([[True,False],[True,False],[False,False]])
    loss=masked_weighted_bce(logits,y,valid)
    expected=torch.nn.functional.binary_cross_entropy_with_logits(logits[:2,:1],y[:2,:1])
    assert torch.allclose(loss,expected)
    loss.backward()
    assert (logits.grad[:,1]==0).all() and (logits.grad[2]==0).all()
    assert torch.isfinite(masked_weighted_bce(logits,y,torch.zeros_like(valid)))
    dataset=type('Data',(),{'y':y.numpy(),'valid':valid.numpy(),'sample_weights':None})()
    pos,neg=class_counts(dataset)
    assert pos.tolist()==[1,0] and neg.tolist()==[1,0]


def test_validation_thresholds_and_metrics_ignore_cutoff_cells():
    y=np.array([[0],[1],[0],[1]],dtype='float32')
    p=np.array([[.1],[.9],[1.],[0.]],dtype='float32')
    valid=np.array([[True],[True],[False],[False]])
    meta=pd.DataFrame({'subject_id':[1,2,3,4],'stay_id':[1,2,3,4]})
    assert select_thresholds(y,p,1,valid)==pytest.approx([.9])
    result=metrics(meta,y,p,[.5],[1],3,1,valid)
    assert (result.windows==2).all() and (result.patients==2).all()
    assert (result.excluded_beyond_discharge==2).all()
    assert (result.value==1).all()
    logits=torch.logit(torch.from_numpy(p).clamp(.001,.999))
    assert torch.allclose(balanced_bce(logits,torch.from_numpy(y),torch.from_numpy(valid)),
                          balanced_bce(logits[:2],torch.from_numpy(y[:2])))


def test_runner_validation_and_clinical_metrics_use_cutoff():
    from torch.utils.data import DataLoader
    logits=torch.tensor([[-2.],[2.],[20.],[-20.]])
    y=torch.tensor([[0.],[1.],[0.],[1.]])
    valid=np.array([[True],[True],[False],[False]])
    batches=[(logits[i],torch.zeros(1),y[i],i) for i in range(4)]
    class Identity(torch.nn.Module):
        def forward(self,latent,labs):return latent
    score=validation_score(Identity(),DataLoader(batches,batch_size=2),'stage2',torch.device('cpu'),valid)
    assert score==pytest.approx(float(balanced_bce(logits[:2],y[:2])))
    meta=pd.DataFrame({'subject_id':[1,2,3,4],'stay_id':[1,2,3,4],
                       'prediction_time':pd.to_datetime(['2020-01-01 08:00']*4),
                       'onset_time':pd.to_datetime([None,'2020-01-01 09:00',None,'2020-01-01 09:00']),
                       'positive':[0,1,0,1]})
    result=clinical_metrics(meta,y.numpy(),logits.sigmoid().numpy(),[.5],[1],valid)
    assert result.positive_stays.iloc[0]==1 and result.detected_stays.iloc[0]==1
    assert result.false_alarm_episodes_per_observed_patient_day.iloc[0]==0


def test_packing_preserves_predictions_and_excludes_discharge_from_inputs(tmp_path):
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    root=Path(c['paths']['processed'])
    for split in ['train','validation','test']:
        ds=Windows(root,split,'stage1')
        meta=pd.read_parquet(root/'arrays'/split/'meta.parquet')
        expected=horizon_validity(meta,c['features']['horizons_hours'],c['features']['forecast_cutoff'])
        assert np.array_equal(ds.valid,expected)
        assert set(np.unique(ds.y))=={0,1}
        assert 'outtime' not in ds.info['features'] and 'outtime' not in ds.info['category_columns']
        assert 'valid_1' not in ds.info['features']
        assert (~ds.valid.any(axis=1)).any()  # Inference retains last-hour windows.
        assert ds.valid[:,0].sum()>ds.valid[:,-1].sum()
        assert ds.valid[meta.positive==1].all()
    stats=pd.read_csv(root/'target_prevalence.csv')
    assert stats.excluded_beyond_discharge.sum()>0
