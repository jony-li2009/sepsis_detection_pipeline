"""Verify rolling known-onset windows and horizon-specific control follow-up."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sepsis_rerun.common import file_hash,horizon_validity,load_config,write_json


def audit():
    result={'rule':'Positive stays: every eligible pre-onset window. Negative stays: prediction_time + horizon <= ICU discharge',
            'targets':'binary 0/1 only; eligibility controls which horizons contribute',
            'scope':'Rolling predictions; y_h(t)=1 if 0 < onset-t <= h, otherwise 0; full lookback required',
            'discharge_is_model_input':False,'datasets':{}}
    split_ids=set()
    for config in ['configs/rerun.yaml','configs/lookback_6bins.yaml']:
        c=load_config(config);root=Path(c['paths']['processed']);horizons=c['features']['horizons_hours']
        m=json.loads((root/'manifest.json').read_text());split_ids.add(m['split_id'])
        source=Path('configs/pre_known_onset')/Path(config).name
        old=Path(load_config(source)['paths']['processed'])
        reference_path=root/'previous_forecast_reference.json'
        reference=json.loads(reference_path.read_text()) if reference_path.exists() else None
        prior_split=(reference['split_id'] if reference else json.loads((old/'manifest.json').read_text())['split_id'])
        if m['split_id']!=prior_split:
            raise ValueError('Pre-cutoff patient partitions changed')
        if reference and (reference['source_processed']!=str(old) or reference['prior_forecast_cutoff']!='icu_discharge'):
            raise ValueError('Historical cutoff reference belongs to another protocol')
        rows=[];summary={}
        for split in ['train','validation','test']:
            folder=root/'arrays'/split;info=json.loads((folder/'manifest.json').read_text())
            forbidden={'outtime','discharge_time','remaining_hours','onset_time','sofa_time','positive'}|{f'valid_{h}' for h in horizons}
            if forbidden&set(info['features']+info['category_columns']):raise ValueError('Discharge metadata entered predictors')
            y=np.load(folder/'y.npy',mmap_mode='r');valid=np.load(folder/'valid.npy',mmap_mode='r')
            if reference:
                saved=reference['arrays'][split]
                for name in ['y.npy','meta.parquet']:
                    if file_hash(folder/name)!=saved[name]['sha256']:
                        raise ValueError('Rolling labels or prediction metadata changed: '+name)
                if list(valid.shape)!=saved['valid.npy']['shape']:
                    raise ValueError('Historical cutoff dimensions differ')
                prior_valid=np.empty(valid.shape,dtype=bool)
                prior_hash=hashlib.sha256()
            else:
                prior_valid=np.load(old/'arrays'/split/'valid.npy',mmap_mode='r')
                prior_y=np.load(old/'arrays'/split/'y.npy',mmap_mode='r')
                if y.shape!=prior_y.shape or not np.array_equal(y,prior_y):
                    raise ValueError('Binary rolling forecast labels changed')
            offset=0
            if not reference:
                prior_meta=iter(pq.ParquetFile(old/'arrays'/split/'meta.parquet').iter_batches(batch_size=100000,columns=['stay_id','prediction_time']))
            for b in pq.ParquetFile(folder/'meta.parquet').iter_batches(batch_size=100000):
                f=b.to_pandas();end=offset+len(f)
                expected=horizon_validity(f,horizons,c['features']['forecast_cutoff'])
                if not np.array_equal(valid[offset:end],expected):raise ValueError('Invalid packed horizon eligibility')
                if not np.isin(y[offset:end],[0,1]).all():raise ValueError('Nonbinary forecast target')
                if not valid[offset:end][f.positive==1].all():raise ValueError('Known-onset positive window excluded')
                if reference:
                    previous=horizon_validity(f,horizons,'icu_discharge')
                    prior_valid[offset:end]=previous
                    prior_hash.update(previous.tobytes(order='C'))
                else:
                    oldmeta=next(prior_meta).to_pandas()
                    if not np.array_equal(f[['stay_id','prediction_time']].to_numpy(),oldmeta.to_numpy()):
                        raise ValueError('Rolling prediction times changed')
                offset=end
            if offset!=len(y):raise ValueError('Packed metadata length differs')
            if reference and (prior_hash.hexdigest()!=saved['valid.npy']['payload_sha256'] or prior_valid.sum(axis=0).tolist()!=saved['valid.npy']['valid_targets_by_horizon']):
                raise ValueError('Reconstructed historical cutoff differs from verified v6 arrays')
            summary[split]={'inference_windows':len(y),'optimization_windows':int(valid.any(axis=1).sum()),
                            'windows_excluded_from_all_horizons':int((~valid.any(axis=1)).sum())}
            for j,h in enumerate(horizons):
                target=y[:,j];keep=valid[:,j]
                rows.append({'split':split,'horizon':h,'eligible_windows':int(keep.sum()),
                             'eligible_positive':int(target[keep].sum()),
                             'eligible_negative':int(keep.sum()-target[keep].sum()),
                             'excluded_beyond_discharge':int((~keep).sum()),
                             'excluded_positive_targets':int(target[~keep].sum()),
                             'restored_known_positive_targets':int(target[keep & ~prior_valid[:,j]].sum())})
        packed=pd.DataFrame(rows)
        prevalence=pd.read_csv(root/'target_prevalence.csv')
        expected=prevalence[prevalence.dataset=='stage1'].sort_values(['split','horizon'])
        ordered=packed.sort_values(['split','horizon'])
        if not np.array_equal(expected.windows.to_numpy(),ordered.eligible_windows.to_numpy()):
            raise ValueError('Preflight and packed horizon counts differ')
        packed.to_csv(root/'discharge_cutoff_audit.csv',index=False)
        result['datasets'][config]={'dataset_id':m['dataset_id'],'split_id':m['split_id'],
            'cohort':json.loads((root/'cohort_flow.json').read_text()),
            'windows':summary,'horizons':rows,
            'stage2_horizon_counts':prevalence[prevalence.dataset=='stage2_grid'].to_dict('records')}
    if len(split_ids)!=1:raise ValueError('Lookback partitions differ')
    result['verification']='All rolling positive windows retained with unchanged binary targets; controls obey discharge boundaries; no onset/discharge metadata in predictors; horizon counts match preflight; patient splits preserved'
    write_json('report/discharge_cutoff_review.json',result)
    lines=['# Rolling forecasts with known onset and control discharge cutoff','',
        'User confirmed rolling predictions at every eligible pre-onset point, rather than one fixed-lead sample per stay/horizon. For positive stays, the observed onset establishes every horizon label: **y_h(t)=1 if 0 < onset-t <= h; otherwise 0**. A full configured lookback is required. Earlier points in a positive stay can be negative for shorter horizons. All these pre-onset windows are eligible regardless of later discharge; no data at or after onset are model inputs.','',
        'For negative stays only, a sample contributes to horizon h when **prediction time + h <= ICU discharge**. Equality is eligible. Longer forecasts crossing discharge are excluded individually. Targets remain binary with no third forecast class.','',
        'Each joint model still outputs all nine horizons. Eligibility flags are applied only to class counts, losses, selection and metrics. Discharge time and these flags are never predictors. Windows with no eligible horizon are excluded from optimization and retained for inference and current-bin latent alignment. Shorter horizons continue to use windows excluded from longer horizons.','',
        'Normalization fits training encoder histories and lab rows that contribute to at least one eligible horizon. The same cutoff is applied to validation balanced BCE, thresholds, common-timestamp lookback selection, patient-bootstrap metrics, clinical alarm metrics and Stage 1-to-Stage 2 transition counts. Frozen Stage 1 caches retain corresponding Stage 2 eligibility arrays.','',
        'The v7 datasets reuse verified observations and the same patient partitions. All 8,396 reserved stays remain excluded. No new BigQuery query or publication GPU training was performed. The superseded v6 rule removed known positive targets when t+h passed discharge; those targets are now restored.','',
        '| Lookback | Horizon | Eligible Stage 1 windows | Excluded control windows | Restored positive targets |',
        '| --- | --- | --- | --- | --- |']
    for config,info in result['datasets'].items():
        hours=load_config(config)['features']['min_encoder_length']*.5
        totals=pd.DataFrame(info['horizons']).groupby('horizon').sum(numeric_only=True)
        for h in [1,6,12]:
            row=totals.loc[h]
            unit='hour' if h==1 else 'hours'
            lines.append(f"| {hours:g} hours | {h} {unit} | {int(row.eligible_windows):,} | {int(row.excluded_beyond_discharge):,} | {int(row.restored_known_positive_targets):,} |")
    lines+=['',result['verification']+'.','',
        'Use `artifacts/sepsis_gpu_bundle_known_onset.tar.gz` or its `_lookback6bins` counterpart, with run prefixes `onset6h` and `onset3h`. Superseded bulk datasets and bundles were selected for authorized storage cleanup; historical reports, manifests and verified compact cutoff references are retained.','']
    Path('report/discharge_cutoff_review.md').write_text('\n'.join(lines))
    print(result['verification'],flush=True)


if __name__=='__main__':audit()
