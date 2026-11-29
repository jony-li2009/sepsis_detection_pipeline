import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sepsis_rerun.common import LABS,VITALS,load_config,targets,write_json,file_hash
from sepsis_rerun.prepare import grid_stay,lab_snapshots,split_patients,prepare,preflight
from sepsis_rerun.arrays import pack
from sepsis_rerun.evaluate import metric_values,metrics,select_thresholds


def config(tmp_path):
    c=load_config('configs/reconstructed_v8_6h.yaml')
    c['paths']={'raw':str(tmp_path/'raw'),'processed':str(tmp_path/'processed'),'runs':str(tmp_path/'runs')}
    c['training'].update(epochs=1,batch_size=128,hidden_size=8,attention_heads=2,hidden_continuous_size=4,accelerator='cpu',bootstrap_repetitions=2)
    return c


def test_timestamp_targets():
    f=pd.DataFrame({'prediction_time':pd.to_datetime(['2020-01-01 00:00','2020-01-01 01:00','2020-01-01 02:00','2020-01-01 03:00']),
                    'onset_time':pd.to_datetime(['2020-01-01 02:00']*3+[None])})
    assert targets(f,[1,2]).tolist()==[[0,1],[1,1],[0,0],[0,0]]


def test_lab_availability_expiry_ties():
    t=pd.Timestamp('2020-01-01')
    labs=pd.DataFrame({'variable':['wbc']*4,'charttime':[t,t,t,t],
                       'storetime':[t+pd.Timedelta(minutes=x) for x in [5,20,20,40]],
                       'labevent_id':[1,2,3,4],'value':[10.,20.,30.,40.]})
    z=lab_snapshots([t+pd.Timedelta(minutes=x) for x in [0,5,19,20,35,90]],labs,.5)
    assert np.isnan(z.wbc.iloc[0])
    assert z.wbc.iloc[1:5].tolist()==[10,10,30,30]
    assert np.isnan(z.wbc.iloc[5])
    assert (z.wbc_available_time.dropna()<=z.prediction_time[z.wbc_available_time.notna()]).all()


def test_split_persistent_patient_level(tmp_path):
    f=pd.DataFrame({'subject_id':list(range(30))*2,'positive':[x%2 for x in range(30)]*2})
    p=tmp_path/'split.parquet'
    a=split_patients(f,p,1);b=split_patients(f,p,1)
    pd.testing.assert_frame_equal(a,b)
    assert not a.subject_id.duplicated().any()
    with pytest.raises(ValueError):split_patients(f,p,2)


def synthetic_raw(c):
    raw=Path(c['paths']['raw']);raw.mkdir(parents=True)
    cohort=[];vitals=[];labs=[]
    t=pd.Timestamp('2020-01-01')
    # Twenty patients in each stratum, two stays for each patient.
    for sid in range(80):
        subject=sid//2;positive=int(subject%2==0)
        onset=t+pd.Timedelta(hours=15) if positive else pd.NaT
        cohort.append({'subject_id':subject,'hadm_id':sid,'stay_id':sid,'intime':t,'outtime':t+pd.Timedelta(hours=24),
                       'onset_time':onset,'positive':positive,'age':55,'gender':'M','icu_type':'MICU','admission_type':'URGENT',
                       'exclusion_reason':'eligible','los_hours':24,'sofa_rows':24})
        for idx in range(1,49):
            pt=t+pd.Timedelta(minutes=idx*30)
            if positive and pt>=onset:continue
            for v in VITALS:
                val={'heart_rate':90,'sbp':120,'dbp':70,'mbp':85,'resp':20,'spo2':98,'temp':37}[v]+(subject%3)*.1
                vitals.append({'stay_id':sid,'bin_index':idx,'variable':v,'source_type':1,'mean_val':val,'last_val':val,
                               'std_val':0.,'count_val':1,'max_available_time':pt,'max_charttime':pt})
        for j,hour in enumerate([1.25,3.25,8.25,13.25,14.25,16.25,22.25]):
            for k,v in enumerate(LABS):
                event=t+pd.Timedelta(hours=hour)
                labs.append({'subject_id':subject,'stay_id':sid,'labevent_id':sid*100+j*10+k,'charttime':event-pd.Timedelta(minutes=10),
                             'storetime':event,'itemid':k,'variable':v,'value':float(k+1+subject%3),'valueuom':'unit','onset_time':onset})
    frames={'cohort':pd.DataFrame(cohort),'vitals':pd.DataFrame(vitals),'labs':pd.DataFrame(labs),'lab_timing':pd.DataFrame(labs)}
    for name,f in frames.items():
        for col in f.select_dtypes(include=['datetime']).columns:f[col]=f[col].astype('datetime64[us]')
        f.to_parquet(raw/(name+'.parquet'),index=False)
    write_json(raw/'manifest.json',{'tables':{name:{'sha256':file_hash(raw/(name+'.parquet'))} for name in frames}})


def test_full_preparation(tmp_path):
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c);preflight(c)
    root=Path(c['paths']['processed'])
    assert json.loads((root/'preflight.json').read_text())['status']=='passed'
    for split in ['train','validation','test']:
        arr=root/'arrays'/split
        x=np.load(arr/'x.npy');y=np.load(arr/'y.npy');start=np.load(arr/'stay_start.npy')
        assert np.isfinite(x).all()
        assert (np.diff(y,axis=1)>=0).all()
        assert (start<=np.arange(len(start))).all()
    a=pd.read_parquet(root/'stage2_grid'/'part-00000.parquet')
    assert a.prediction_time.dt.minute.isin([0,30]).all()
    assert (a.stage1_bin_time==a.prediction_time).all()
    assert (a.prediction_time>=pd.Timestamp('2020-01-01 06:00')).all()


def test_metrics_cluster_and_degenerate():
    y=np.array([0,0,1,1]);p=np.array([.1,.2,.8,.9])
    assert metric_values(y,p,.5)['auprc']==1
    assert metric_values(np.zeros(4),p,.5)['auprc'] is None
    meta=pd.DataFrame({'subject_id':[1,1,2,2],'stay_id':[1,1,2,2]})
    r=metrics(meta,y[:,None],p[:,None],[.5],[1],10,1)
    assert set(r.weighting)=={'bin','stay_balanced'}
    assert (r.value==1).all()
    assert select_thresholds(y[:,None],p[:,None],1)==[.8]


@pytest.mark.parametrize('kind',['stage1','single_tft','lstm'])
def test_cpu_training(tmp_path,kind):
    pytest.importorskip('torch')
    from sepsis_rerun.train import train,predict,cache_latents
    from sepsis_rerun.evaluate import evaluate,evaluate_workflow
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    run=train(c,kind,kind)
    probabilities=predict(c,run/'best.pt','test')
    assert probabilities.shape[1]==9
    assert np.isfinite(probabilities).all()
    evaluate(c,run/'best.pt',repetitions=2)
    if kind=='stage1':
        cache=tmp_path/'cache';cache_latents(c,run/'best.pt',cache)
        stage2=train(c,'stage2','stage2',cache)
        evaluate(c,stage2/'best.pt',cache,repetitions=2)
        evaluate_workflow(c,run/'best.pt',stage2/'best.pt',cache,repetitions=2)
        assert (stage2/'test_metrics_workflow_bins.csv').exists()


def test_balanced_loss_weights_only_positives():
    torch=pytest.importorskip('torch')
    from sepsis_rerun.models import balanced_bce
    from torch.nn import functional as F
    logits=torch.tensor([[2.],[0.],[-1.]])
    y=torch.tensor([[1.],[0.],[0.]])
    raw=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    assert torch.allclose(balanced_bce(logits,y),(raw[0]+raw[1:].mean())/2)
    weighted=F.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor([3.]),reduction='none')
    assert torch.allclose(weighted[1:],raw[1:])
    assert torch.allclose(weighted[0],raw[0]*3)


def test_masks_empty_lab_and_future_vital(tmp_path):
    from sepsis_rerun.fast_prepare import build_chunk
    c=config(tmp_path);synthetic_raw(c)
    raw=Path(c['paths']['raw'])
    cohort=pd.read_parquet(raw/'cohort.parquet').iloc[:1].copy()
    cohort['split']='train';cohort['eligible_bins']=29
    vital=pd.read_parquet(raw/'vitals.parquet');vital=vital[vital.stay_id==0]
    # First-row delta is masked; completely absent labs stay missing after preprocessing.
    labs=pd.read_parquet(raw/'labs.parquet').iloc[:0]
    a,b,_=build_chunk(cohort,vital,labs,c)
    assert a.wbc.isna().all() and (a.wbc_missing==1).all()
    assert a.heart_rate_delta_missing.iloc[0]==1
    assert b.empty
    bad=vital.copy();bad.loc[bad.index[0],'max_available_time']=pd.Timestamp('2025-01-01')
    with pytest.raises(ValueError,match='Future vital'):build_chunk(cohort,bad,labs,c)


def test_report_and_bundle(tmp_path,monkeypatch):
    import shutil,tarfile
    from sepsis_rerun.report import build_report
    from sepsis_rerun.cli import bundle
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    checklist=Path('report/sepsis_rerun_checklist.yaml').read_text()
    monkeypatch.chdir(tmp_path)
    Path('report').mkdir();Path('report/sepsis_rerun_checklist.yaml').write_text(checklist)
    build_report(c)
    text=Path('report/rerun_evidence.md').read_text()
    assert 'Pending corrected GPU training' in text
    # Test the exact allowlist used for the uploadable bundle.
    for folder in ['src','scripts','notebooks','configs','archieve']:
        Path(folder).mkdir()
    Path('README.md').write_text('test');Path('pyproject.toml').write_text('test')
    Path('configs/rerun.yaml').write_text('test')
    Path('configs/local_environment.lock.txt').write_text('test')
    Path('archieve/gbq_credentials.json').write_text('never include this')
    c['paths']['processed']='processed'
    bundle(c,'configs/rerun.yaml','bundle.tar.gz')
    with tarfile.open('bundle.tar.gz') as archive:
        names=archive.getnames()
    assert 'report/sepsis_rerun_checklist.yaml' in names
    assert not any('credentials' in n for n in names)
    assert not any(n.startswith('raw/') for n in names)


def test_default_specimens_match_archive():
    import ast
    c=load_config('configs/rerun_archived_blood.yaml')
    tree=ast.parse(Path('archieve/sepsis_data.py').read_text())
    archived=None
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='sepsis3_specimens' for t in node.targets):
            archived=ast.literal_eval(node.value)
    assert archived is not None
    assert c['cohort']['sepsis_specimens']==archived
    assert c['cohort']['onset_selection']=='infection_first'
    assert c['paths']['processed']!=load_config('configs/rerun_all_specimens.yaml')['paths']['processed']


def test_specimen_parameter_bound_and_applied_after_event_selection():
    from sepsis_rerun.sql import cohort_cte,queries
    from sepsis_rerun.extract import query_parameters
    c=load_config('configs/rerun_archived_blood.yaml')
    c['cohort']['outcome_table']=None
    c['cohort']['sepsis_specimens']=["BLOOD 'quoted' CULTURE"]
    sql=cohort_cte(c)
    assert "BLOOD 'quoted' CULTURE" not in sql
    assert sql.index('QUALIFY ROW_NUMBER()') < sql.index('specimen IN UNNEST(@sepsis_specimens)')
    assert 'ORDER BY soi.suspected_infection_time, soi.antibiotic_time, soi.culture_time, s.endtime' in sql
    assert 'LEFT JOIN qualifying q USING(stay_id)' in sql
    params=query_parameters(c)
    assert params[0].values==c['cohort']['sepsis_specimens']
    assert all('@sepsis_specimens' in text for text in queries(c).values())
    c['cohort']['sepsis_specimens']=None
    assert query_parameters(c)==[]
    assert '@sepsis_specimens' not in cohort_cte(c)
    assert 'selected_event' in cohort_cte(c) # filtering can change without changing event ordering
    c['cohort']['onset_selection']='earliest_sofa'
    assert 'MIN(s.endtime)' in cohort_cte(c)


@pytest.mark.parametrize('value',[[], 'BLOOD', [''], [1]])
def test_invalid_specimen_configuration(value):
    from sepsis_rerun.common import validate_cohort_config
    with pytest.raises(ValueError,match='sepsis_specimens'):
        validate_cohort_config({'sepsis_specimens':value})


def test_saved_outcomes_preserve_selected_specimens():
    from sepsis_rerun.sql import cohort_cte
    c=load_config('configs/rerun_archived_blood.yaml')
    sql=cohort_cte(c)
    assert 'FROM `mimic4-sepsis-468620.sepsis3.sepsis3_pos`' in sql
    assert 'SAFE_CAST(stay_id AS INT64)' in sql
    assert 'DATETIME(sofa_time)' in sql
    assert 'WHERE sepsis3 = TRUE' in sql
    assert 'ROW_NUMBER()' not in sql
    assert 'specimen IN UNNEST(@sepsis_specimens)' in sql
    c['cohort']['sepsis_specimens']=None
    assert 'specimen IN UNNEST' not in cohort_cte(c)


@pytest.mark.parametrize('value',['bad', 'project.dataset.table` WHERE TRUE --', 12])
def test_invalid_saved_outcome_table(value):
    from sepsis_rerun.common import validate_cohort_config
    with pytest.raises(ValueError,match='outcome_table'):
        validate_cohort_config({'outcome_table':value,'onset_selection':'infection_first'})


def test_saved_outcomes_reject_changed_selection():
    from sepsis_rerun.common import validate_cohort_config
    with pytest.raises(ValueError,match='preserves infection_first'):
        validate_cohort_config({'outcome_table':'project.dataset.table','onset_selection':'earliest_sofa'})


def test_duplicate_cohort_rejected(tmp_path):
    c=config(tmp_path);synthetic_raw(c)
    path=Path(c['paths']['raw'])/'cohort.parquet'
    frame=pd.read_parquet(path)
    pd.concat([frame,frame.iloc[:1]]).to_parquet(path,index=False)
    manifest=Path(c['paths']['raw'])/'manifest.json'
    content=json.loads(manifest.read_text())
    content['tables']['cohort']['sha256']=file_hash(path)
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError,match='exactly one row'):
        prepare(c)
