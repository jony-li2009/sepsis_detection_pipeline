import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sepsis_rerun.common import LABS,SOURCE_CATS,load_config
from sepsis_rerun.sql import queries
from sepsis_rerun.phenotype import official_sql
from sepsis_rerun.fast_prepare import build_chunk
from sepsis_rerun.prepare import prepare
from sepsis_rerun.arrays import pack
from test_pipeline import config,synthetic_raw
import pytest


def test_official_query_preserves_sql_and_versions():
    c=load_config('configs/rerun_official_reconstructed.yaml')
    original=Path(c['cohort']['official_sql']).read_text().strip().rstrip(';')
    assert official_sql(c)==original.replace('physionet-data.mimiciv_derived',c['bigquery']['derived'])
    q=queries(c)
    assert 'unknown_no_sofa' in q['cohort']
    assert 'ce.charttime AS available_time' in q['vitals']
    assert 'ce.charttime < c.onset_time' in q['vitals']
    assert 'ce.storetime < c.onset_time' not in q['vitals']
    c['features']['vital_availability']='storetime'
    assert 'ce.storetime < c.onset_time' in queries(c)['vitals']


def test_precomputed_labels_are_read_without_reconstruction():
    c=load_config('configs/pre_reconstructed_v8/rerun.yaml')
    assert c['cohort']['definition']=='official_precomputed'
    q=queries(c)
    assert 'SELECT * FROM `physionet-data.mimiciv_3_1_derived.sepsis3` WHERE sepsis3 = TRUE' in q['cohort']
    assert 'suspicion_of_infection' not in q['cohort']
    assert 'sofa_24hours >= 2' not in q['cohort']
    assert 'q.sofa_time' in q['cohort']
    assert 'unknown_no_sofa' in q['cohort']
    assert 'specimen' not in q['cohort']
    c['cohort']['sepsis_specimens']=['BLOOD']
    with pytest.raises(ValueError,match='all specimens'):queries(c)


def test_precomputed_probe_accepts_official_schema_without_specimen(monkeypatch,tmp_path):
    from types import SimpleNamespace
    import sepsis_rerun.extract as module
    c=load_config('configs/pre_reconstructed_v8/rerun.yaml');c['paths']['raw']=str(tmp_path)
    schema=[SimpleNamespace(name=name,field_type=kind) for name,kind in [('stay_id','INTEGER'),('sofa_time','DATETIME'),('sepsis3','BOOLEAN')]]
    class Client:
        def get_table(self,ident):return SimpleNamespace(num_rows=2,modified='2025-11-10',schema=schema)
        def query(self,sql,job_config):
            rows=([SimpleNamespace(attribute='mimic_code_commit_hash',value=c['cohort']['official_commit'])]
                  if '_metadata' in sql else [SimpleNamespace(n=2,stays=2)])
            return SimpleNamespace(result=lambda:iter(rows),job_id='test')
    monkeypatch.setattr(module,'client',lambda c:Client())
    result=module.probe(c)
    assert result[c['cohort']['outcome_table']]['positive_stays']==2


def test_stage2_refreshes_every_bin_even_after_labs_expire(tmp_path):
    c=config(tmp_path);synthetic_raw(c)
    c['features']['lab_lookback_hours']=.5
    raw=Path(c['paths']['raw'])
    cohort=pd.read_parquet(raw/'cohort.parquet').iloc[:1].copy()
    cohort['split']='train';cohort['eligible_bins']=29
    vitals=pd.read_parquet(raw/'vitals.parquet');vitals=vitals[vitals.stay_id==0]
    labs=pd.read_parquet(raw/'labs.parquet');labs=labs[(labs.stay_id==0)&(labs.storetime==pd.Timestamp('2020-01-01 01:15'))]
    grid,stage2,_=build_chunk(cohort,vitals,labs,c)
    assert len(stage2)==18
    assert (stage2.prediction_time.diff().dropna()==pd.Timedelta(minutes=30)).all()
    assert (stage2.stage1_bin_time==stage2.prediction_time).all()
    assert (stage2[[v+'_missing' for v in LABS]]==1).all().all()
    assert (grid.loc[grid.prediction_eligible,'bin_index']>=12).all()


def test_full_histories_keep_early_bins_but_do_not_score_them(tmp_path):
    from sepsis_rerun.train import Windows
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    ds=Windows(c['paths']['processed'],'train','stage1')
    meta=pd.read_parquet(Path(c['paths']['processed'])/'arrays/train/meta.parquet')
    assert (meta.prediction_time>=pd.Timestamp('2020-01-01 06:00')).all()
    x,cat,_,_=ds[0]
    assert len(x)==12 and cat.shape[1]==10
    assert all(v not in ds.info['features'] for v in SOURCE_CATS)
    count=ds.info['features'].index('heart_rate_count_val')
    assert np.allclose(x[:,count],np.log(2))
    assert len(ds.x)>len(ds)


def test_lookback_variant_reuses_patient_partitions(tmp_path):
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    variant=copy.deepcopy(c)
    variant['features'].update(min_encoder_length=6,max_encoder_length=6)
    variant['paths']['processed']=str(tmp_path/'three_hour')
    prepare(variant);pack(variant)
    from sepsis_rerun.train import Windows
    a=Windows(c['paths']['processed'],'train','stage1');b=Windows(variant['paths']['processed'],'train','stage1')
    assert len(b)>len(a) and len(b[0][0])==6
    assert a.info['split_id']==b.info['split_id']


def test_lstm_fill_cannot_cross_window_or_change_masks():
    from sepsis_rerun.train import fill_vital_window
    from sepsis_rerun.prepare import feature_columns
    columns=feature_columns();x=np.zeros((3,len(columns)),dtype='float32')
    ix={name:j for j,name in enumerate(columns)}
    x[1,ix['heart_rate_measured_flag']]=1
    x[1,ix['heart_rate_last_val']]=2
    z=fill_vital_window(x.copy(),columns)
    assert z[:,ix['heart_rate_last_val']].tolist()==[0,2,2]
    assert z[:,ix['heart_rate_measured_flag']].tolist()==[0,1,0]
    assert fill_vital_window(x[2:].copy(),columns)[0,ix['heart_rate_last_val']]==0
