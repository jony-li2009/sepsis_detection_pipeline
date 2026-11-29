import pandas as pd
import pyarrow.parquet as pq
from sepsis_rerun.reuse import reuse_plan,merge_observations


def test_plan_requeries_new_controls_and_newly_eligible_stays():
    old=pd.DataFrame({'stay_id':[1,2,3],'subject_id':[10,20,30],'hadm_id':[10,20,30],
        'intime':pd.to_datetime(['2020-01-01']*3),'outtime':pd.to_datetime(['2020-01-02']*3),
        'age':[50]*3,'gender':['F']*3,'icu_type':['MICU']*3,'admission_type':['EMERGENCY']*3,
        'onset_time':pd.to_datetime(['2020-01-01 06:00','2020-01-01 08:00','2019-12-31 00:00']),
        'exclusion_reason':['eligible','eligible','onset_at_or_before_admission']})
    new=old.copy();new.loc[new.stay_id.isin([2,3]),'onset_time']=pd.NaT;new['exclusion_reason']='eligible'
    assert reuse_plan(old,new)=={'vitals':[2,3],'labs':[3],'lab_timing':[3]}


def test_stream_merge_replaces_truncated_stays_and_adds_full_history(tmp_path):
    old=pd.DataFrame({'stay_id':[1,2,3],'bin_index':[1,1,1],'variable':['hr']*3,'value':[10,20,30]})
    new=pd.DataFrame({'stay_id':[2,2,4],'bin_index':[1,20,1],'variable':['hr']*3,'value':[21,25,40]})
    old.to_parquet(tmp_path/'old.parquet',index=False);new.to_parquet(tmp_path/'extra.parquet',index=False)
    count=merge_observations(tmp_path/'old.parquet',tmp_path/'extra.parquet',tmp_path/'out.parquet',[2,4],['stay_id','bin_index','variable'])
    out=pd.read_parquet(tmp_path/'out.parquet')
    assert count==5 and out.stay_id.tolist()==[1,2,2,3,4]
    assert out.loc[out.stay_id==2,'value'].tolist()==[21,25]
    assert out.loc[out.stay_id==2,'bin_index'].max()==20


def test_lab_timing_reuse_refreshes_onset_metadata(tmp_path):
    old=pd.DataFrame({'stay_id':[1,2],'charttime':pd.to_datetime(['2020-01-01']*2),
                      'onset_time':pd.to_datetime(['2020-01-01 06:00']*2)})
    old.to_parquet(tmp_path/'old.parquet',index=False)
    onsets=pd.Series(pd.to_datetime(['2020-01-01 06:00',None]),index=[1,2])
    merge_observations(tmp_path/'old.parquet',None,tmp_path/'out.parquet',[],['stay_id','charttime'],onsets)
    out=pd.read_parquet(tmp_path/'out.parquet')
    assert pd.isna(out.loc[out.stay_id==2,'onset_time']).all()
    assert out.loc[out.stay_id==1,'onset_time'].iloc[0]==onsets.loc[1]
