"""Reuse verified observations when switching to official materialized labels."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from .common import digest,file_hash,write_json
from .extract import extract
from .sql import queries


def reuse_plan(old,new):
    old=old.set_index('stay_id');new=new.set_index('stay_id')
    if set(old.index)!=set(new.index):raise ValueError('Stay populations differ')
    new=new.loc[old.index]
    for col in ['subject_id','hadm_id','intime','outtime','age','gender','icu_type','admission_type']:
        if not old[col].equals(new[col]):raise ValueError('Source stay metadata differs: '+col)
    old_ids=set(old.index[old.exclusion_reason=='eligible'])
    new_ids=set(new.index[new.exclusion_reason=='eligible'])
    if not old_ids<=new_ids:raise ValueError('Reuse requires the old eligible cohort to be a subset')
    added=new_ids-old_ids
    same_onset=(old.onset_time==new.onset_time)|(old.onset_time.isna()&new.onset_time.isna())
    changed=set(old.index[~same_onset])&new_ids
    return {'vitals':sorted(added|changed),'labs':sorted(added),'lab_timing':sorted(added)}


def merge_observations(source,supplement,dest,replace_ids,sort_keys,onsets=None):
    """Merge sorted Parquet streams; replace whole stays for changed vital cutoffs."""
    original=pq.ParquetFile(source);schema=original.schema_arrow
    replacement=pa.array(replace_ids,type=pa.int64())
    extra=iter(pq.ParquetFile(supplement).iter_batches(batch_size=100000)) if supplement else iter([])
    pending=next(extra,None);position=0;count=0
    def consume(upper):
        nonlocal pending,position
        chunks=[]
        while pending is not None:
            ids=pending.column(pending.schema.get_field_index('stay_id')).to_numpy()
            end=len(ids) if upper is None else int(np.searchsorted(ids,upper,side='right'))
            if end>position:chunks.append(pa.Table.from_batches([pending.slice(position,end-position)]).cast(schema))
            position=end
            if end<len(ids):break
            pending=next(extra,None);position=0
        return chunks
    if onsets is not None:
        lookup_ids=pa.array(onsets.index.to_numpy(),type=pa.int64())
        lookup_values=pa.array(onsets.to_numpy(),type=schema.field('onset_time').type)
    with pq.ParquetWriter(dest,schema,compression='zstd') as writer:
        def emit(chunks):
            nonlocal count
            if not chunks:return
            table=pa.concat_tables(chunks).sort_by([(key,'ascending') for key in sort_keys])
            if onsets is not None:
                values=pc.take(lookup_values,pc.index_in(table['stay_id'],value_set=lookup_ids))
                table=table.set_column(schema.get_field_index('onset_time'),'onset_time',values)
            writer.write_table(table);count+=len(table)
        for batch in original.iter_batches(batch_size=100000):
            table=pa.Table.from_batches([batch])
            upper=int(table['stay_id'][-1].as_py())
            if replace_ids:table=table.filter(pc.invert(pc.is_in(table['stay_id'],value_set=replacement)))
            emit([table]+consume(upper))
        emit(consume(None))
    return count


def reuse_features(source_config,target_config,dry_run=False):
    if source_config['cohort'].get('definition')!='official_mimic' or target_config['cohort'].get('definition')!='official_precomputed':
        raise ValueError('Reuse is restricted to official reconstruction -> materialized table')
    for group in ['features','bigquery']:
        if source_config[group]!=target_config[group]:raise ValueError('Source settings differ: '+group)
    for key in ['minimum_age','minimum_los_hours','maximum_los_hours','require_sofa_coverage','require_all_vitals']:
        if source_config['cohort'][key]!=target_config['cohort'][key]:raise ValueError('Cohort rules differ: '+key)
    source=Path(source_config['paths']['raw']);target=Path(target_config['paths']['raw'])
    old=pd.read_parquet(source/'cohort.parquet');new=pd.read_parquet(target/'cohort.parquet')
    plan=reuse_plan(old,new)
    print('Stays requiring supplementary queries:',{key:len(ids) for key,ids in plan.items()},flush=True)
    old_manifest=json.loads((source/'manifest.json').read_text())
    if old_manifest['config_id']!=digest(source_config):raise ValueError('Source configuration identity differs')
    canonical=queries(target_config);overrides={}
    clause="cohort AS (SELECT * FROM audited WHERE exclusion_reason='eligible')"
    for name,ids in plan.items():
        if not ids:continue
        assert canonical[name].count(clause)==1
        restricted=clause[:-1]+' AND stay_id IN ('+','.join(map(str,ids))+'))'
        overrides[name]=canonical[name].replace(clause,restricted)
    delta_config=copy.deepcopy(target_config)
    delta_config['paths']['raw']=str(target/'supplementary_exports')
    if overrides:delta_manifest=extract(delta_config,dry_run=dry_run,query_overrides=overrides)
    else:delta_manifest={'tables':{}}
    if dry_run:return plan
    manifest_path=target/'manifest.json';manifest=json.loads(manifest_path.read_text())
    for name in ['vitals','labs','lab_timing']:
        dest=target/(name+'.parquet');prior=manifest['tables'].get(name)
        if prior and file_hash(dest)==prior['sha256']:
            print('Verified reused export:',name,flush=True);continue
        old_info=old_manifest['tables'][name]
        if old_info['sql_id']!=digest(queries(source_config)[name]):raise ValueError('Source SQL identity differs: '+name)
        if file_hash(source/(name+'.parquet'))!=old_info['sha256']:raise ValueError('Source checksum differs: '+name)
        supplement=Path(delta_config['paths']['raw'])/(name+'.parquet') if plan[name] else None
        if supplement and file_hash(supplement)!=delta_manifest['tables'][name]['sha256']:raise ValueError('Supplement checksum differs')
        keys={'vitals':['stay_id','bin_index','variable'],'labs':['stay_id','storetime','labevent_id'],'lab_timing':['stay_id','charttime','labevent_id']}[name]
        partial=dest.with_suffix('.partial.parquet')
        count=merge_observations(source/(name+'.parquet'),supplement,partial,plan[name] if name=='vitals' else [],keys,
                                 new.set_index('stay_id').onset_time if name=='lab_timing' else None)
        partial.replace(dest);(target/(name+'.sql')).write_text(canonical[name])
        manifest['tables'][name]={'rows':count,'sha256':file_hash(dest),'sql_id':digest(canonical[name]),
            'materialization':'verified source reuse plus complete replacement/addition of affected stays',
            'source_file':str(source/(name+'.parquet')),'source_sha256':old_info['sha256'],
            'source_job_id':old_info['job_id'],'supplement':delta_manifest['tables'].get(name),'supplement_stays':len(plan[name])}
        write_json(manifest_path,manifest);print('Merged',name,count,'rows',flush=True)
    write_json(target/'feature_reuse.json',{'source':str(source),'target':str(target),
        'supplement_stays':{key:len(ids) for key,ids in plan.items()},
        'vital_policy':'Replace entire affected stays so formerly positive controls are not onset-truncated',
        'lab_policy':'Source labs cover full ICU periods; append newly eligible stays and refresh audit onset metadata'})
    return plan
