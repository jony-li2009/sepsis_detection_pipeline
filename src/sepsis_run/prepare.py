import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .common import (VITALS, LABS, FIELDS, STATIC_CATS, SOURCE_CATS, RANGES, LAB_RANGES, OFFICIAL_DEFINITIONS,
                     digest, file_hash, targets, horizon_validity, write_json)


def iter_stays(path):
    """Yield complete stays from a stay-sorted export, bounded by one batch + one stay."""
    pending = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100000):
        frame = batch.to_pandas()
        if pending is not None:
            frame = pd.concat([pending,frame],ignore_index=True)
        if frame.empty:
            continue
        last = frame.stay_id.iloc[-1]
        for sid,g in frame[frame.stay_id != last].groupby('stay_id',sort=False):
            yield int(sid),g
        pending=frame[frame.stay_id == last]
    if pending is not None and not pending.empty:
        yield int(pending.stay_id.iloc[0]),pending


def split_patients(cohort,path,seed):
    patients=cohort.groupby('subject_id').positive.max().sort_index()
    cohort_id=digest([(int(i),int(v)) for i,v in patients.items()])
    path=Path(path)
    if path.exists():
        split=pd.read_parquet(path)
        meta=json.loads(path.with_suffix('.json').read_text())
        if meta['cohort_id']!=cohort_id or meta['seed']!=seed:
            raise ValueError('Saved split does not match cohort/seed; use a new dataset version')
        if split.subject_id.duplicated().any() or set(split.subject_id)!=set(patients.index):
            raise ValueError('Patient split is incomplete or duplicated')
        return split
    rng=np.random.default_rng(seed)
    rows=[]
    for label,g in patients.groupby(patients):
        ids=rng.permutation(g.index.to_numpy())
        # Stratify at patient level and retain all stays; no control subsampling.
        n=len(ids); a=int(np.floor(.70*n)); b=int(np.floor(.15*n))
        if min(a,b,n-a-b)==0:
            raise ValueError('Each patient stratum needs at least 7 patients for three splits')
        for name,subset in [('train',ids[:a]),('validation',ids[a:a+b]),('test',ids[a+b:])]:
            rows.extend((int(s),name,int(label)) for s in subset)
    split=pd.DataFrame(rows,columns=['subject_id','split','patient_positive']).sort_values('subject_id').reset_index(drop=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    split.to_parquet(path,index=False)
    write_json(path.with_suffix('.json'),{'seed':seed,'cohort_id':cohort_id,'split_id':digest(rows)})
    return split


def grid_stay(stay,vitals,c):
    # Prediction at the END of an admission-relative bin. No onset-relative grid.
    end=stay.outtime if pd.isna(stay.onset_time) else min(stay.outtime,stay.onset_time)
    duration=(end-stay.intime).total_seconds()
    n=int(np.floor(duration/1800))
    times=stay.intime+pd.to_timedelta(np.arange(1,n+1)*30,unit='min')
    if pd.notna(stay.onset_time):
        times=times[times<stay.onset_time]
    n=len(times)
    frame=pd.DataFrame({'bin_index':np.arange(1,n+1),'prediction_time':times})
    for col in ['subject_id','stay_id','onset_time','outtime','positive','age']+STATIC_CATS:
        frame[col]=getattr(stay,col)
    frame['onset_time']=pd.to_datetime(frame.onset_time)
    frame['elapsed_hours']=frame.bin_index*.5
    for v in VITALS:
        g=vitals[vitals.variable==v].set_index('bin_index')
        for field in ['mean_val','last_val']:
            g[field]=g[field].clip(*RANGES[v])
        for field in ['mean_val','std_val','last_val','count_val','source_type']:
            frame[v+'_'+field]=frame.bin_index.map(g[field])
        observed=frame[v+'_count_val'].notna()
        frame[v+'_measured_flag']=observed.astype('float32')
        frame[v+'_count_val']=frame[v+'_count_val'].fillna(0)
        frame[v+'_source_type']=frame[v+'_source_type'].fillna(0)
        # No forward/back filling of values; delta refers only to the adjacent bin.
        frame[v+'_delta_last']=frame[v+'_last_val'].diff()
        frame[v+'_delta_missing']=frame[v+'_delta_last'].isna().astype('float32')
        available=frame.bin_index.map(g.max_available_time)
        chart=frame.bin_index.map(g.max_charttime)
        if ((available>frame.prediction_time)|(chart>frame.prediction_time)).any():
            raise ValueError('Future vital measurement entered a bin')
    frame['shock_index']= (frame.heart_rate_mean_val/frame.sbp_mean_val).clip(0,5)
    frame['pulse_pressure']=(frame.sbp_mean_val-frame.dbp_mean_val).clip(0,150)
    for x in ['shock_index','pulse_pressure']:
        frame[x+'_missing']=frame[x].isna().astype('float32')
    y=targets(frame,c['features']['horizons_hours'])
    for j,h in enumerate(c['features']['horizons_hours']):
        frame[f'y_{h}']=y[:,j]
        frame[f'valid_{h}']=horizon_validity(frame,[h],c['features'].get('forecast_cutoff','none'))[:,0]
    return frame


def lab_snapshots(times,labs,lookback_hours):
    """Exact as-of availability, all simultaneous results included, deterministic ties."""
    out=pd.DataFrame({'prediction_time':pd.to_datetime(times)})
    # No result becomes available before collection; negative-delay rows excluded and audited.
    labs=labs[labs.storetime.notna() & labs.charttime.notna() & (labs.charttime<=labs.storetime)].copy()
    labs=labs.sort_values(['storetime','charttime','labevent_id'])
    for v in LABS:
        g=labs[labs.variable==v].drop_duplicates('storetime',keep='last')
        if g.empty:
            out[v]=np.nan
            out[v+'_available_time']=pd.NaT
        else:
            z=pd.merge_asof(out[['prediction_time']].sort_values('prediction_time'),
                            g[['storetime','value']],left_on='prediction_time',right_on='storetime',
                            tolerance=pd.Timedelta(hours=lookback_hours),direction='backward')
            out[v]=z.value.clip(*LAB_RANGES[v]).to_numpy()
            out[v+'_available_time']=z.storetime.to_numpy()
        out[v+'_missing']=out[v].isna().astype('float32')
        if (out[v+'_available_time']>out.prediction_time).any():
            raise ValueError('Future laboratory result entered snapshot')
    return out


class Shards:
    def __init__(self,root,name):
        self.root=Path(root)/name
        self.root.mkdir(parents=True,exist_ok=True)
        self.pending=[];self.n=0;self.part=0
    def add(self,frame):
        if frame.empty:return
        self.pending.append(frame);self.n+=len(frame)
        if self.n>=100000:self.flush()
    def flush(self):
        if not self.pending:return
        frame=pd.concat(self.pending,ignore_index=True)
        frame.to_parquet(self.root/f'part-{self.part:05d}.parquet',index=False,compression='zstd')
        self.pending=[];self.n=0;self.part+=1


def prepare(c):
    raw,root=Path(c['paths']['raw']),Path(c['paths']['processed'])
    complete=root/'manifest.json'
    raw_manifest=json.loads((raw/'manifest.json').read_text())
    for name,info in raw_manifest['tables'].items():
        if file_hash(raw/(name+'.parquet'))!=info['sha256']:
            raise ValueError('Raw data checksum mismatch: '+name)
    identity=digest({'config':c,'raw':raw_manifest})
    if complete.exists():
        m=json.loads(complete.read_text())
        if m['dataset_id']!=identity:raise ValueError('Existing processed version differs')
        print('Processed dataset already complete; running preflight',flush=True)
        return preflight(c)
    if (root/'stage1').exists():
        raise ValueError('Incomplete processing detected; select a fresh processed directory. Saved splits will never be overwritten.')
    root.mkdir(parents=True,exist_ok=True)
    audited=pd.read_parquet(raw/'cohort.parquet')
    if audited.stay_id.isna().any() or audited.stay_id.duplicated().any():
        raise ValueError('Extracted cohort must contain exactly one row per ICU stay')
    cohort=audited[audited.exclusion_reason=='eligible'].copy()
    from .reserve import assert_primary_isolation
    assert_primary_isolation(cohort,c)
    missing_icu_times=int((cohort.intime.isna()|cohort.outtime.isna()).sum())
    cohort=cohort[cohort.intime.notna()&cohort.outtime.notna()]
    end=cohort.outtime.where(cohort.onset_time.isna(),cohort.onset_time)
    seconds=(end-cohort.intime).dt.total_seconds()
    cohort['eligible_bins']=np.floor(seconds/1800).astype('int64')
    exact=(cohort.onset_time.notna()) & (seconds%1800==0)
    cohort.loc[exact,'eligible_bins']-=1
    empty_grid=int((cohort.eligible_bins<1).sum())
    cohort=cohort[cohort.eligible_bins>=1]
    bounds=cohort.set_index('stay_id').eligible_bins
    usable=set()
    for sid,g in iter_stays(raw/'vitals.parquet'):
        if sid not in bounds.index:continue
        valid=g[(g.bin_index>=1)&(g.bin_index<=bounds.loc[sid])]
        if not valid.empty and (not c['cohort']['require_all_vitals'] or set(valid.variable)==set(VITALS)):
            usable.add(sid)
    missing=cohort[~cohort.stay_id.isin(usable)]
    cohort=cohort[cohort.stay_id.isin(usable)]
    # Assign patients before lookback/vital exclusions so history variants share partitions.
    split_pool=audited[audited.exclusion_reason=='eligible'].copy()
    split_path=raw/'patient_split.parquet' if c['cohort'].get('definition') in OFFICIAL_DEFINITIONS else root/'patient_split.parquet'
    splits=split_patients(split_pool,split_path,c['seed'])
    if split_path.parent!=root:
        import shutil
        shutil.copy2(split_path,root/'patient_split.parquet')
        shutil.copy2(split_path.with_suffix('.json'),root/'patient_split.json')
    cohort=cohort.merge(splits[['subject_id','split']],on='subject_id',validate='many_to_one')
    cohort.to_parquet(root/'cohort.parquet',index=False)
    from .fast_prepare import build_chunk
    staymap=cohort.set_index('stay_id',drop=False)
    labiter=iter(iter_stays(raw/'labs.parquet'))
    current=next(labiter,None)
    stage1,stage2=Shards(root,'stage1'),Shards(root,stage2_name(c))
    ids=[];vg=[];lg=[];processed=0;excluded_events=0
    def flush_chunk():
        nonlocal processed,excluded_events
        if not ids:return
        labs=pd.concat(lg,ignore_index=True) if lg else pd.read_parquet(raw/'labs.parquet',filters=[('stay_id','==',-1)])
        grid,event,excluded=build_chunk(staymap.loc[ids].reset_index(drop=True),pd.concat(vg,ignore_index=True),labs,c)
        stage1.add(grid);stage2.add(event)
        processed+=len(ids);excluded_events+=excluded
        if processed%5000==0:print('Prepared',processed,'/',len(cohort),'stays',flush=True)
        ids.clear();vg.clear();lg.clear()
    for sid,g in iter_stays(raw/'vitals.parquet'):
        if sid not in staymap.index:continue
        while current is not None and current[0]<sid:current=next(labiter,None)
        ids.append(sid);vg.append(g)
        if current is not None and current[0]==sid:lg.append(current[1])
        if len(ids)>=500:flush_chunk()
    flush_chunk();stage1.flush();stage2.flush()
    write_json(root/'cohort_flow.json',{'raw_stays':len(audited),'sql_exclusions':audited.exclusion_reason.value_counts().to_dict(),
                                      'missing_icu_times':missing_icu_times,'no_eligible_bins':empty_grid,'excluded_lab_events_before_grid_or_after_onset':excluded_events,'no_usable_vitals':len(missing),'final_stays':len(cohort),
                                      'final_patients':int(cohort.subject_id.nunique())})
    import shutil
    for filename in ['source_schema.json','stay_labels_manifest.json','lookback_duration_eligibility.csv','feature_reuse.json','reservation_manifest.json']:
        if (raw/filename).exists():shutil.copy2(raw/filename,root/filename)
    latency_audit(raw,root)
    vital_timing_audit(raw,root,c)
    observed_history_report(root,c)
    fit_normalization(root,c)
    write_json(complete,{'dataset_id':identity,'config':c,'raw_manifest':raw_manifest,
                        'split_id':json.loads((root/'patient_split.json').read_text())['split_id']})
    return preflight(c)


def feature_columns():
    vitals=[f'{v}_{f}' for v in VITALS for f in FIELDS if f!='source_type']+[v+'_delta_missing' for v in VITALS]
    return ['age','elapsed_hours']+vitals+['shock_index','pulse_pressure','shock_index_missing','pulse_pressure_missing']


def read_parts(root,name,split=None):
    for p in sorted((Path(root)/name).glob('*.parquet')):
        f=pd.read_parquet(p)
        if split is not None:f=f[f.split==split]
        if not f.empty:yield f


def fit_normalization(root,c):
    cols=feature_columns()+LABS+[x+'_missing' for x in LABS]
    # Indicators, categorical source codes, counts remain unscaled; continuous NaNs -> 0 after z-score.
    scale=[x for x in cols if not x.endswith(('flag','missing','source_type','count_val'))]
    sums={x:np.zeros(3,dtype='float64') for x in scale}
    cats={x:set() for x in STATIC_CATS}
    for kind in ['stage1',stage2_name(c)]:
        for f in read_parts(root,kind,'train'):
            if kind=='stage1' and 'history_used' in f:f=f[f.history_used]
            elif kind!='stage1':
                eligible=horizon_validity(f,c['features']['horizons_hours'],c['features'].get('forecast_cutoff','none')).any(axis=1)
                f=f[eligible]
            for x in scale:
                if x not in f or (kind!='stage1' and x not in LABS):continue
                if kind=='stage1' and x in LABS:continue # lab normalization uses training event snapshots
                z=f[x].dropna().to_numpy(dtype='float64')
                sums[x]+=np.array([len(z),z.sum(),np.square(z).sum()])
            if kind=='stage1':
                for x in cats:cats[x].update(f[x].astype(str).unique())
    stats={}
    for x,(n,s,ss) in sums.items():
        mean=s/n if n else 0.; std=np.sqrt(max(ss/n-mean*mean,0)) if n else 1.
        stats[x]={'mean':float(mean),'std':float(std if std>1e-8 else 1.),'n':int(n)}
    categories={x:{v:j+1 for j,v in enumerate(sorted(s))} for x,s in cats.items()}
    categories.update({x:{'1':1,'2':2,'3':3} for x in SOURCE_CATS})
    write_json(Path(root)/'normalization.json',{'continuous':stats,'categories':categories,
                                             'stage1_features':feature_columns(),'lab_features':LABS+[x+'_missing' for x in LABS],
                                             'placeholder':0.0,'fit_split':'train'})


def stage2_name(c):
    return 'stage2_grid' if c['features'].get('stage2_sampling')=='grid' else 'stage2_events'


def vital_timing_audit(raw,root,c):
    totals={}
    for batch in pq.ParquetFile(Path(raw)/'vitals.parquet').iter_batches(batch_size=100000):
        f=batch.to_pandas()
        if 'mean_documentation_delay_minutes' not in f:continue
        for v,g in f.groupby('variable'):
            z=totals.setdefault(v,{'measurements':0,'missing_storetime':0,'negative_delay':0,'documented':0,'delay_sum':0.})
            n=g.count_val.sum();missing=g.missing_storetime_count.sum()
            z['measurements']+=int(n);z['missing_storetime']+=int(missing)
            z['negative_delay']+=int(g.negative_delay_count.sum())
            z['documented']+=int(n-missing)
            z['delay_sum']+=float((g.mean_documentation_delay_minutes*(g.count_val-g.missing_storetime_count)).sum())
    rows=[{'vital':v,'clock':c['features']['vital_availability'],**{k:z[k] for k in ['measurements','missing_storetime','negative_delay']},'mean_documentation_delay_minutes':z['delay_sum']/z['documented'] if z['documented'] else None} for v,z in totals.items()]
    pd.DataFrame(rows).to_csv(Path(root)/'vital_timing_audit.csv',index=False)


def observed_history_report(root,c):
    from .history_report import CANDIDATE_BINS
    totals={h:{'positive_stays':0,'negative_stays':0,'stage1_windows':0,'stage2_windows':0} for h in CANDIDATE_BINS}
    counts={}
    for f in read_parts(root,'stage1'):
        for sid,g in f.groupby('stay_id',sort=False):
            observed=g[[v+'_measured_flag' for v in VITALS]].max(axis=1).to_numpy()>0
            prefix=np.r_[0,np.cumsum(observed)];ends=np.arange(len(g))
            required = c['features'].get('required_history_vitals', [])
            if required:
                measured = g[[v+'_measured_flag' for v in required]].to_numpy() > 0
                required_prefix = np.vstack([np.zeros(len(required), dtype=np.int64), np.cumsum(measured, axis=0)])
            # Activation includes the first valid lab result even if all labs later expire.
            if 'first_lab_available_time' in g:
                active=(g.first_lab_available_time.notna()&(g.prediction_time>=g.first_lab_available_time)).to_numpy()
            else:active=np.maximum.accumulate((g[[v+'_missing' for v in LABS]].min(axis=1).to_numpy()==0).astype(int))>0
            usable=horizon_validity(g,c['features']['horizons_hours'],c['features'].get('forecast_cutoff','none')).any(axis=1)
            primary=(g.prediction_eligible&usable).sum()
            counts[int(sid)]=int(primary)
            for h in CANDIDATE_BINS:
                eligible=(ends+1>=h)&((prefix[ends+1]-prefix[np.maximum(0,ends-h+1)])>=c['features'].get('minimum_observed_history_bins',1))&usable
                if required:
                    eligible &= (required_prefix[ends+1] > required_prefix[np.maximum(0,ends-h+1)]).all(axis=1)
                z=totals[h]
                if eligible.any():z['positive_stays' if g.positive.iloc[0] else 'negative_stays']+=1
                z['stage1_windows']+=int(eligible.sum());z['stage2_windows']+=int((eligible&active).sum())
    pd.DataFrame([{'history_bins':h,'history_hours':h*.5,**z} for h,z in totals.items()]).to_csv(Path(root)/'lookback_observed_eligibility.csv',index=False)
    cohort=pd.read_parquet(Path(root)/'cohort.parquet')
    cohort['training_windows']=cohort.stay_id.map(counts).fillna(0).astype(int)
    cohort['training_eligible']=cohort.training_windows>0
    cohort.to_parquet(Path(root)/'cohort.parquet',index=False)
    flow_path=Path(root)/'cohort_flow.json'
    if flow_path.exists():
        flow=json.loads(flow_path.read_text());eligible=cohort[cohort.training_eligible]
        flow.update(history_stays=len(cohort),history_patients=int(cohort.subject_id.nunique()),
                    excluded_insufficient_history_or_no_recent_vitals=int((~cohort.training_eligible).sum()),
                    final_stays=len(eligible),final_patients=int(eligible.subject_id.nunique()),
                    final_positive_stays=int((eligible.positive==1).sum()),
                    final_negative_stays=int((eligible.positive==0).sum()))
        write_json(flow_path,flow)


def latency_audit(raw,root):
    f=pd.read_parquet(raw/'lab_timing.parquet')
    included=pd.read_parquet(Path(root)/'cohort.parquet',columns=['stay_id']).stay_id
    f=f[f.stay_id.isin(included)]
    f['delay_minutes']=(f.storetime-f.charttime).dt.total_seconds()/60
    rows=[]
    for name,g in [('overall',f)]+list(f.groupby('variable')):
        z=g.delay_minutes.dropna();q=z.quantile([.25,.5,.75])
        rows.append({'lab':name,'n':len(g),'missing_storetime':int(g.storetime.isna().sum()),
                     'negative_delays':int((z<0).sum()),'median_minutes':float(q.loc[.5]) if len(z) else None,
                     'q25_minutes':float(q.loc[.25]) if len(z) else None,'q75_minutes':float(q.loc[.75]) if len(z) else None,
                     'cross_onset':int(((g.charttime<g.onset_time)&(g.onset_time<g.storetime)).sum())})
    pd.DataFrame(rows).to_csv(Path(root)/'lab_timing_audit.csv',index=False)
    unit=f.groupby(['variable','valueuom'],dropna=False).size().reset_index(name='n')
    unit.to_csv(Path(root)/'lab_units.csv',index=False)


def preflight(c):
    root=Path(c['paths']['processed'])
    splits=pd.read_parquet(root/'patient_split.parquet')
    from .reserve import assert_primary_isolation, reserved_stays
    held=reserved_stays(c)
    if c['cohort'].get('reservation',{}).get('exclude_other_patient_stays') and splits.subject_id.isin(held.subject_id).any():
        raise ValueError('Reserved patients entered primary patient splits')
    if splits.subject_id.duplicated().any():raise ValueError('Split overlap')
    patient_map=splits.set_index('subject_id').split
    stats=[]
    horizons=c['features']['horizons_hours']
    for kind in ['stage1',stage2_name(c)]:
        summary={}
        for f in read_parts(root,kind):
            assert_primary_isolation(f,c)
            required = c['features'].get('required_history_vitals', [])
            if kind == 'stage1' and required:
                from .minimum_data import history_presence
                ends = np.arange(len(f))
                starts = ends - f.groupby('stay_id', sort=False).cumcount().to_numpy()
                left = np.maximum(starts, ends-c['features']['max_encoder_length']+1)
                observed = f[[v+'_measured_flag' for v in required]].to_numpy() > 0
                present = history_presence(observed, left, ends).all(axis=1)
                any_observed = f[[v+'_measured_flag' for v in VITALS]].to_numpy().max(axis=1) > 0
                prefix = np.r_[0, np.cumsum(any_observed)]
                expected_eligible = (present & (ends-starts+1 >= c['features']['min_encoder_length'])
                                     & (prefix[ends+1]-prefix[left] >= c['features'].get('minimum_observed_history_bins', 1)))
                if not np.array_equal(expected_eligible, f.prediction_eligible.to_numpy()):
                    raise ValueError('Minimum vital history eligibility differs from observed measurements')
            if not (f.subject_id.map(patient_map)==f.split).all():raise ValueError('Patient assigned to wrong split')
            if ((f.onset_time.notna()) & (f.prediction_time>=f.onset_time)).any():raise ValueError('Post-onset input')
            expected=targets(f,horizons)
            if not np.array_equal(f[[f'y_{h}' for h in horizons]].to_numpy(),expected):raise ValueError('Incorrect horizon labels')
            if not (np.diff(expected,axis=1)>=0).all():raise ValueError('Non-nested horizon targets')
            valid=horizon_validity(f,horizons,c['features'].get('forecast_cutoff','none'))
            if not np.array_equal(f[[f'valid_{h}' for h in horizons]].to_numpy(dtype=bool),valid):
                raise ValueError('Incorrect discharge cutoff eligibility')
            if (np.diff(valid.astype(int),axis=1)>0).any():raise ValueError('Non-nested horizon eligibility')
            for v in LABS:
                if (f[v+'_available_time']>f.prediction_time).any():raise ValueError('Future lab')
                delay=f.prediction_time-f[v+'_available_time']
                if (delay>pd.Timedelta(hours=c['features']['lab_lookback_hours'])).any():raise ValueError('Stale lab')
            if kind!='stage1' and ((f.stage1_bin_time>f.prediction_time)|f.stage1_bin_time.isna()).any():raise ValueError('Invalid latent alignment')
            if kind=='stage2_grid' and not (f.stage1_bin_time==f.prediction_time).all():raise ValueError('Stage 2 must refresh the current latent')
            if kind=='stage1' and 'prediction_eligible' in f:f=f[f.prediction_eligible]
            for name,g in f.groupby('split'):
                for h in horizons:
                    eligible=g[g[f'valid_{h}']]
                    z=summary.setdefault((name,h),{'patients':set(),'stays':set(),'windows':0,'positive':0,'counts':{},'excluded':0})
                    z['excluded']+=len(g)-len(eligible)
                    z['patients'].update(eligible.subject_id);z['stays'].update(eligible.stay_id);z['windows']+=len(eligible)
                    z['positive']+=int(eligible[f'y_{h}'].sum())
                    for sid,n in eligible.groupby('stay_id').size().items():z['counts'][int(sid)]=z['counts'].get(int(sid),0)+int(n)
        for (split,h),z in summary.items():
            counts=np.array(list(z['counts'].values()))
            stats.append({'dataset':kind,'split':split,'horizon':h,'patients':len(z['patients']),'stays':len(z['stays']),
                          'windows':z['windows'],'excluded_beyond_discharge':z['excluded'],
                          'positive':z['positive'],'negative':z['windows']-z['positive'],
                          'prevalence':float(z['positive']/z['windows']) if z['windows'] else None,
                          'windows_per_stay_min':int(counts.min()) if len(counts) else None,
                          'windows_per_stay_median':float(np.median(counts)) if len(counts) else None,
                          'windows_per_stay_max':int(counts.max()) if len(counts) else None})
    pd.DataFrame(stats).to_csv(root/'target_prevalence.csv',index=False)
    cohort=pd.read_parquet(root/'cohort.parquet')
    if 'training_eligible' in cohort:cohort=cohort[cohort.training_eligible]
    rows=[]
    for split,g in cohort.groupby('split'):
        rows.append({'split':split,'patients':g.subject_id.nunique(),'icu_stays':len(g),'positive_stays':int(g.positive.sum()),'negative_stays':int((g.positive==0).sum()),'positive_prevalence':g.positive.mean()})
    pd.DataFrame(rows).to_csv(root/'cohort_by_split.csv',index=False)
    raw=pd.read_parquet(Path(c['paths']['raw'])/'cohort.parquet')
    delta=(raw.onset_time-raw.intime).dt.total_seconds()/3600
    write_json(root/'onset_timing.json',{'at_or_before_0':int((delta<=0).sum()),'0_to_6':int(((delta>0)&(delta<=6)).sum()),
                                      '6_to_12':int(((delta>6)&(delta<12)).sum()),'at_least_12':int((delta>=12).sum())})
    write_json(root/'preflight.json',{'status':'passed','scope':'data_and_labels',
                                    'required_history_vitals':c['features'].get('required_history_vitals', []),
                                    'checks':['patient_disjoint','reserved_cohort_isolation','pre_onset_only','timestamp_labels','nested_horizons','discharge_cutoff_by_horizon','lab_asof','lab_lookback','latent_time_alignment'],
                                    'training_and_manuscript_checks':'pending'})
    print(pd.DataFrame(stats).to_string(index=False),flush=True)
    return stats
