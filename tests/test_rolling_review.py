import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from sepsis_rerun.common import file_hash
from sepsis_rerun.rolling_review import RollingWindows,review,ordering


def checkpoint(tmp_path,monkeypatch):
    from test_anchor_dataset import prepared_anchors
    from sepsis_rerun.anchor_dataset import prepare_anchored
    from sepsis_rerun.horizons import configure_horizons
    from sepsis_rerun.train import train
    c,source,cache=prepared_anchors(tmp_path);anchored=tmp_path/'anchored'
    prepare_anchored(source,cache,anchored)
    c['paths']['processed']=str(anchored)
    c['features']['rolling_source_dataset_id']=json.loads((source/'manifest.json').read_text())['dataset_id']
    c['features']['rolling_source_normalization_sha256']=file_hash(source/'normalization.json')
    monkeypatch.chdir(tmp_path);c,_=configure_horizons(c,[1])
    torch.set_num_threads(2);run=train(c,'stage1','rolling-bridge-test')
    return run/'best.pt',source,c


def test_rolling_validation_uses_all_pre_onset_windows_and_does_not_update_model(tmp_path,monkeypatch):
    path,source,c=checkpoint(tmp_path,monkeypatch)
    before=file_hash(path);original=np.load
    def guard(p,*args,**kwargs):
        assert 'test' not in Path(p).parts,'Validation review read test arrays'
        return original(p,*args,**kwargs)
    monkeypatch.setattr(np,'load',guard)
    output=tmp_path/'rolling_validation';rows=review(path,source,output,batch_size=128)
    assert file_hash(path)==before
    original_ds=RollingWindows(source,'validation','stage1',[1])
    assert rows[0]['positive_windows']==int((original_ds.y*original_ds.valid).sum())
    # The rolling source has two one-hour positive windows for each stay.
    assert rows[0]['positive_windows']==2*rows[0]['positive_stays']
    anchored_positive=json.loads((Path(c['paths']['processed'])/'audit.json').read_text())['splits']['validation']['per_horizon'][0]['positive_targets']
    assert rows[0]['positive_windows']==2*anchored_positive
    assert json.loads((output/'review.json').read_text())['onset_used_as_model_input'] is False
    cached=review(path,source,output,batch_size=128)
    assert cached[0]['auroc']==rows[0]['auroc']


def test_source_mismatch_and_unlocked_test_are_rejected_before_test_arrays(tmp_path,monkeypatch):
    path,source,_=checkpoint(tmp_path,monkeypatch);original=np.load
    def guard(p,*args,**kwargs):
        assert 'test' not in Path(p).parts,'Rejected test accessed its arrays'
        return original(p,*args,**kwargs)
    monkeypatch.setattr(np,'load',guard)
    with pytest.raises(ValueError,match='already locked'):
        review(path,source,tmp_path/'invalid_test',split='test')
    state=torch.load(path,weights_only=False)
    state['metadata']['config']['features']['rolling_source_dataset_id']='different_source'
    bad=tmp_path/'wrong.pt';torch.save(state,bad)
    with pytest.raises(ValueError,match='pinned source'):
        review(bad,source,tmp_path/'wrong_review')


def test_locked_synthetic_test_reuses_validation_thresholds(tmp_path,monkeypatch):
    path,source,_=checkpoint(tmp_path,monkeypatch);output=tmp_path/'validation_lock'
    val=review(path,source,output,batch_size=128,lock_selection=True)
    test=review(path,source,tmp_path/'test_evaluation',split='test',batch_size=128,
                locked_validation=output/'locked_selection.json')
    assert test[0]['threshold']==val[0]['threshold']
    assert json.loads((tmp_path/'test_evaluation/review.json').read_text())['thresholds_fit_split']=='validation'
    lock=json.loads((output/'locked_selection.json').read_text());lock['identity']['checkpoint_sha256']='different'
    (output/'bad_lock.json').write_text(json.dumps(lock))
    with pytest.raises(ValueError,match='does not match'):
        review(path,source,tmp_path/'bad_test',split='test',locked_validation=output/'bad_lock.json')


def test_horizon_ordering_and_alarm_gaps():
    from sepsis_rerun.evaluate import clinical_metrics
    z=np.array([[.6,.2,.8],[.1,.4,.5]])
    v=np.array([[True,True,True],[True,False,True]])
    report=ordering(z,v,[1,6,12])
    assert report['pairs'][0]['jointly_eligible_windows']==1
    assert report['pairs'][0]['raw_score_decreases']==1
    assert not ordering(z[:,:1],v[:,:1],[1])['applicable']
    meta=pd.DataFrame({'stay_id':[1,1],'positive':[0,0],'onset_time':pd.to_datetime([None,None]),
                       'prediction_time':pd.to_datetime(['2020-01-01 06:00','2020-01-01 08:00'])})
    out=clinical_metrics(meta,np.zeros((2,1)),np.ones((2,1)),[.5],[1])
    assert out.false_alarm_episodes_per_observed_patient_day.iloc[0]==48
