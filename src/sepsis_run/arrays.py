"""Pack versioned parquet into memory-mapped arrays for inexpensive GPU streaming."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import STATIC_CATS, SOURCE_CATS, LABS, digest, write_json
from .prepare import read_parts, feature_columns


def normalize(f,cols,stats):
    x=f[cols].to_numpy(dtype='float32',copy=True)
    for j,col in enumerate(cols):
        if col.endswith('_count_val'):x[:,j]=np.log1p(x[:,j])
        if col in stats['continuous']:
            z=stats['continuous'][col]
            x[:,j]=(x[:,j]-z['mean'])/z['std']
    return np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)


def pack(c):
    root=Path(c['paths']['processed'])
    manifest=json.loads((root/'manifest.json').read_text())
    stats=json.loads((root/'normalization.json').read_text())
    cols=feature_columns()+LABS+[x+'_missing' for x in LABS]
    categorical_cols=STATIC_CATS+SOURCE_CATS
    target_cols=[f'y_{h}' for h in c['features']['horizons_hours']]
    valid_cols=[f'valid_{h}' for h in c['features']['horizons_hours']]
    for split in ['train','validation','test']:
        out=root/'arrays'/split
        complete=out/'manifest.json'
        identity=digest({'dataset_id':manifest['dataset_id'],'normalization':stats})
        if complete.exists():
            if json.loads(complete.read_text())['array_id']!=identity:raise ValueError('Stale packed arrays')
            continue
        out.mkdir(parents=True,exist_ok=True)
        n=sum(len(f) for f in read_parts(root,'stage1',split))
        windows=sum(int(f.prediction_eligible.sum()) for f in read_parts(root,'stage1',split))
        if windows==0:raise ValueError('Empty eligible prediction split: '+split)
        x=np.lib.format.open_memmap(out/'x.npy',mode='w+',dtype='float32',shape=(n,len(cols)))
        cat=np.lib.format.open_memmap(out/'cat.npy',mode='w+',dtype='int64',shape=(n,len(categorical_cols)))
        y=np.lib.format.open_memmap(out/'y.npy',mode='w+',dtype='float32',shape=(windows,len(target_cols)))
        valid=np.lib.format.open_memmap(out/'valid.npy',mode='w+',dtype='bool',shape=(windows,len(target_cols)))
        indices=np.lib.format.open_memmap(out/'prediction_indices.npy',mode='w+',dtype='int64',shape=(windows,))
        start=np.lib.format.open_memmap(out/'stay_start.npy',mode='w+',dtype='int64',shape=(n,))
        meta=[];offset=0;prediction_offset=0
        for f in read_parts(root,'stage1',split):
            f=f.sort_values(['stay_id','prediction_time']).reset_index(drop=True)
            m=len(f)
            x[offset:offset+m]=normalize(f,cols,stats)
            for j,col in enumerate(categorical_cols):
                values=f[col].astype('int64').astype(str) if col in SOURCE_CATS else f[col].astype(str)
                cat[offset:offset+m,j]=values.map(stats['categories'][col]).fillna(0).to_numpy(dtype='int64')
            eligible=np.flatnonzero(f.prediction_eligible.to_numpy());w=len(eligible)
            y[prediction_offset:prediction_offset+w]=f.iloc[eligible][target_cols].to_numpy(dtype='float32')
            valid[prediction_offset:prediction_offset+w]=f.iloc[eligible][valid_cols].to_numpy(dtype=bool)
            indices[prediction_offset:prediction_offset+w]=offset+eligible
            starts=f.groupby('stay_id',sort=False).prediction_time.transform(lambda z:z.index[0]).to_numpy(dtype='int64')+offset
            start[offset:offset+m]=starts
            meta.append(f.iloc[eligible][['subject_id','stay_id','prediction_time','onset_time','outtime','positive']].assign(row_index=np.arange(prediction_offset,prediction_offset+w),history_row_index=offset+eligible))
            offset+=m
            prediction_offset+=w
        for z in [x,cat,y,valid,start,indices]:z.flush()
        pd.concat(meta,ignore_index=True).to_parquet(out/'meta.parquet',index=False)
        write_json(complete,{'array_id':identity,'dataset_id':manifest['dataset_id'],'split_id':manifest['split_id'],
                             'rows':windows,'history_rows':n,'features':cols,'vital_feature_count':len(feature_columns()),
                             'category_columns':categorical_cols,'min_encoder_length':c['features']['min_encoder_length'],
                             'max_encoder_length':c['features']['max_encoder_length'],
                             'required_history_vitals':c['features'].get('required_history_vitals', []),
                             'categories':stats['categories'],'horizons':c['features']['horizons_hours'],
                             'forecast_cutoff':c['features'].get('forecast_cutoff','none'),
                             'training_rows':int(valid.any(axis=1).sum()),
                             'valid_targets_by_horizon':valid.sum(axis=0).tolist()})
        print('Packed',split,windows,'eligible windows from',n,'history bins',flush=True)
