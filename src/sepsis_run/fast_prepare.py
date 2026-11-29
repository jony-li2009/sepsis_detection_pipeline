"""Vectorized bounded-memory construction, shared by synthetic and full cohort runs."""
import numpy as np
import pandas as pd
from .common import LABS,VITALS,STATIC_CATS,RANGES,LAB_RANGES,targets,horizon_validity


def snapshots(frame,labs,lookback):
    out=frame.copy()
    out['prediction_time']=out.prediction_time.astype('datetime64[ns]')
    out['original_order']=np.arange(len(out))
    valid=labs[labs.storetime.notna() & labs.charttime.notna() & (labs.charttime<=labs.storetime)].copy()
    valid['storetime']=valid.storetime.astype('datetime64[ns]')
    valid['charttime']=valid.charttime.astype('datetime64[ns]')
    valid=valid.sort_values(['storetime','charttime','labevent_id'])
    for v in LABS:
        g=valid[valid.variable==v].drop_duplicates(['stay_id','storetime'],keep='last')
        if g.empty:
            out[v]=np.nan;out[v+'_available_time']=pd.NaT
        else:
            z=pd.merge_asof(out[['stay_id','prediction_time','original_order']].sort_values('prediction_time'),
                            g[['stay_id','storetime','value']].sort_values('storetime'),by='stay_id',
                            left_on='prediction_time',right_on='storetime',direction='backward',
                            tolerance=pd.Timedelta(hours=lookback)).sort_values('original_order')
            out[v]=z.value.clip(*LAB_RANGES[v]).to_numpy();out[v+'_available_time']=z.storetime.to_numpy()
        out[v+'_missing']=out[v].isna().astype('float32')
    return out.drop(columns='original_order')


def build_chunk(cohort,vitals,labs,c):
    lengths=cohort.eligible_bins.to_numpy(dtype='int64')
    selector=np.repeat(np.arange(len(cohort)),lengths)
    grid=cohort.iloc[selector][['subject_id','stay_id','onset_time','outtime','positive','age','split']+STATIC_CATS].reset_index(drop=True)
    indices=np.concatenate([np.arange(1,n+1) for n in lengths])
    grid['bin_index']=indices
    grid['prediction_time']=cohort.intime.iloc[selector].to_numpy()+pd.to_timedelta(indices*30,unit='min')
    grid['elapsed_hours']=indices*.5
    vitals=vitals.copy()
    for v in VITALS:
        mask=vitals.variable==v
        for field in ['mean_val','last_val']:vitals.loc[mask,field]=vitals.loc[mask,field].clip(*RANGES[v])
    fields=['mean_val','std_val','last_val','count_val','source_type','max_available_time','max_charttime']
    wide=vitals.pivot(index=['stay_id','bin_index'],columns='variable',values=fields)
    wide.columns=[v+'_'+f for f,v in wide.columns]
    grid=grid.merge(wide.reset_index(),on=['stay_id','bin_index'],how='left',validate='one_to_one')
    for v in VITALS:
        for field in fields:
            col=v+'_'+field
            if col in grid and not field.endswith('time'):
                grid[col]=pd.to_numeric(grid[col]).astype('float64')
    for v in VITALS:
        for field in fields:
            col=v+'_'+field
            if col not in grid:grid[col]=pd.NaT if field.endswith('time') else np.nan
        if ((grid[v+'_max_available_time']>grid.prediction_time)|(grid[v+'_max_charttime']>grid.prediction_time)).any():
            raise ValueError('Future vital in grid')
        grid=grid.drop(columns=[v+'_max_available_time',v+'_max_charttime'])
        grid[v+'_measured_flag']=grid[v+'_count_val'].notna().astype('float32')
        grid[v+'_count_val']=grid[v+'_count_val'].fillna(0)
        grid[v+'_source_type']=grid[v+'_source_type'].fillna(0)
        grid[v+'_delta_last']=grid.groupby('stay_id',sort=False)[v+'_last_val'].diff()
        grid[v+'_delta_missing']=grid[v+'_delta_last'].isna().astype('float32')
    grid['shock_index']=(grid.heart_rate_mean_val/grid.sbp_mean_val).clip(0,5)
    grid['pulse_pressure']=(grid.sbp_mean_val-grid.dbp_mean_val).clip(0,150)
    for x in ['shock_index','pulse_pressure']:grid[x+'_missing']=grid[x].isna().astype('float32')
    grid=snapshots(grid,labs,c['features']['lab_lookback_hours'])
    y=targets(grid,c['features']['horizons_hours'])
    validity=horizon_validity(grid,c['features']['horizons_hours'],c['features'].get('forecast_cutoff','none'))
    for j,h in enumerate(c['features']['horizons_hours']):
        grid[f'y_{h}']=y[:,j]
        grid[f'valid_{h}']=validity[:,j]
    grid['prediction_eligible']=False
    grid['history_used']=False
    minimum=c['features']['min_encoder_length'];maximum=c['features']['max_encoder_length']
    observed=grid[[v+'_measured_flag' for v in VITALS]].max(axis=1).to_numpy()>0
    required = c['features'].get('required_history_vitals', [])
    required_observed = grid[[v+'_measured_flag' for v in required]].to_numpy() > 0
    for _,indices_group in grid.groupby('stay_id',sort=False).indices.items():
        pos=np.asarray(indices_group)
        prefix=np.r_[0,np.cumsum(observed[pos])]
        endpoints=np.arange(len(pos))
        counts=prefix[endpoints+1]-prefix[np.maximum(0,endpoints-maximum+1)]
        eligible=(endpoints+1>=minimum)&(counts>=c['features'].get('minimum_observed_history_bins',1))
        if required:
            from .minimum_data import history_presence
            eligible &= history_presence(required_observed[pos], np.maximum(0,endpoints-maximum+1), endpoints).all(axis=1)
        grid.loc[pos,'prediction_eligible']=eligible
        # Normalization uses encoders that contribute to at least one horizon.
        selected=endpoints[eligible & validity[pos].any(axis=1)]
        differences=np.zeros(len(pos)+1,dtype=int)
        np.add.at(differences,np.maximum(0,selected-maximum+1),1)
        np.add.at(differences,selected+1,-1)
        grid.loc[pos,'history_used']=np.cumsum(differences[:-1])>0
    usable=labs[labs.storetime.notna() & labs.charttime.notna() & (labs.charttime<=labs.storetime)]
    usable=usable.copy()
    usable['storetime']=usable.storetime.astype('datetime64[ns]')
    if c['features'].get('stage2_sampling')=='grid':
        first=usable.groupby('stay_id').storetime.min()
        activation=grid.stay_id.map(first)
        grid['first_lab_available_time']=activation
        active=grid.prediction_eligible & activation.notna() & (grid.prediction_time>=activation)
        columns=['subject_id','stay_id','prediction_time','onset_time','outtime','positive','split']+LABS+[v+'_missing' for v in LABS]+[v+'_available_time' for v in LABS]+[f'y_{h}' for h in c['features']['horizons_hours']]+[f'valid_{h}' for h in c['features']['horizons_hours']]
        events=grid.loc[active,columns].copy()
        events['stage1_bin_time']=events.prediction_time
        events['first_lab_available_time']=activation.loc[active]
        return grid,events.reset_index(drop=True),0
    events=usable[['stay_id','storetime']].drop_duplicates().rename(columns={'storetime':'prediction_time'})
    events=events.merge(cohort[['subject_id','stay_id','intime','outtime','onset_time','positive','split']],on='stay_id',validate='many_to_one')
    valid=(events.prediction_time>=events.intime+pd.Timedelta(minutes=30)) & (events.prediction_time<=events.outtime)
    valid &= events.onset_time.isna() | (events.prediction_time<events.onset_time)
    excluded=len(events)-int(valid.sum())
    events=events[valid].drop(columns=['intime']).sort_values(['stay_id','prediction_time']).reset_index(drop=True)
    events=snapshots(events,labs,c['features']['lab_lookback_hours'])
    if not events.empty:
        events=pd.merge_asof(events.sort_values('prediction_time'),grid[['stay_id','prediction_time']].rename(columns={'prediction_time':'stage1_bin_time'}).sort_values('stage1_bin_time'),by='stay_id',left_on='prediction_time',right_on='stage1_bin_time',direction='backward')
        events=events.sort_values(['stay_id','prediction_time']).reset_index(drop=True)
    else:events['stage1_bin_time']=pd.to_datetime([])
    y=targets(events,c['features']['horizons_hours'])
    validity=horizon_validity(events,c['features']['horizons_hours'],c['features'].get('forecast_cutoff','none'))
    for j,h in enumerate(c['features']['horizons_hours']):
        events[f'y_{h}']=y[:,j]
        events[f'valid_{h}']=validity[:,j]
    return grid,events,excluded
