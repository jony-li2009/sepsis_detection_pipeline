import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from sepsis_rerun.validation_review import loss_values,calibration,review,infer_logits


def test_logit_loss_handles_saturation_and_masks():
    y=np.array([[0.],[1.],[0.],[1.],[0.]])
    z=np.array([[100.],[-100.],[-100.],[100.],[np.nan]])
    valid=np.array([[True],[True],[True],[True],[False]])
    row=loss_values(y,z,valid,[3.])[0]
    assert row['positive_mean_bce']==50 and row['negative_mean_bce']==50
    assert row['balanced_bce']==50 and row['ordinary_bce']==50
    assert row['weighted_bce_using_training_weights']==100


def test_calibration_includes_exact_zero_and_one():
    ece,rows=calibration(np.array([0.,1.]),np.array([0.,1.]))
    assert ece==0 and [r['bin'] for r in rows]==[0,9]
    assert sum(r['windows'] for r in rows)==2


def test_checkpoint_review_matches_recorded_loss_and_never_reads_test(tmp_path,monkeypatch):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    from sepsis_rerun.train import train
    import sepsis_rerun.validation_review as module
    torch.set_num_threads(2)
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    run=train(c,'lstm','review')
    original=np.load
    def guard(path,*args,**kwargs):
        assert 'test' not in Path(path).parts, 'Checkpoint review accessed test data'
        return original(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',guard)
    output=tmp_path/'review_output'
    result=review([run/'epoch_001.pt'],output,device='cpu',batch_size=128,include_train=True)
    assert abs(result.iloc[0].validation_bce_difference_from_recorded)<1e-6
    metrics=pd.read_csv(output/'per_horizon_metrics.csv')
    assert len(metrics)==18 and set(metrics.split)=={'train','validation'}
    assert metrics.loc[metrics.split=='validation','auprc'].between(0,1).all()
    assert json.loads((output/'review.json').read_text())['test_accessed'] is False
    def forbidden(*a,**kw):raise AssertionError('Cached logits were recomputed')
    monkeypatch.setattr(module,'make_model',forbidden)
    review([run/'epoch_001.pt'],output,device='cpu',batch_size=128,include_train=True)
    bad=torch.load(run/'epoch_001.pt',weights_only=False);bad['metadata']['dataset_id']='wrong'
    torch.save(bad,tmp_path/'bad.pt')
    with pytest.raises(ValueError,match='identity mismatch'):
        infer_logits(c,tmp_path/'bad.pt','validation',tmp_path/'wrong')
    with pytest.raises(ValueError,match='never accesses test'):
        infer_logits(c,run/'epoch_001.pt','test',tmp_path/'test_review')
