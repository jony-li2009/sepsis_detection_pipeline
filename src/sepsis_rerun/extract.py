import json
from pathlib import Path
import google.auth
from google.cloud import bigquery, bigquery_storage
import pyarrow as pa
import pyarrow.parquet as pq
from .common import OFFICIAL_DEFINITIONS, digest, file_hash, write_json
from .sql import queries


def query_parameters(c):
    specimens = c['cohort'].get('sepsis_specimens')
    return [] if specimens is None else [bigquery.ArrayQueryParameter('sepsis_specimens', 'STRING', specimens)]


def client(c):
    b = c['bigquery']
    credentials, _ = google.auth.load_credentials_from_file(
        b['credentials'], scopes=['https://www.googleapis.com/auth/cloud-platform'])
    return bigquery.Client(project=b['project'], credentials=credentials, location=b['location'])


def probe(c):
    cl = client(c)
    report = {}
    for key,tables in [('hosp',['patients','admissions','labevents','d_labitems']),
                       ('icu',['icustays','chartevents','d_items']),
                       ('derived',['sofa','suspicion_of_infection','sepsis3','_metadata'])]:
        for name in tables:
            ident = c['bigquery'][key]+'.'+name
            t = cl.get_table(ident)
            report[ident] = {'rows':t.num_rows,'modified':str(t.modified),
                              'columns':{x.name:x.field_type for x in t.schema}}
    if c['cohort'].get('definition') in OFFICIAL_DEFINITIONS:
        job=cl.query(f"SELECT attribute,value FROM `{c['bigquery']['derived']}._metadata`",job_config=bigquery.QueryJobConfig(maximum_bytes_billed=1000000000))
        metadata={row.attribute:row.value for row in job.result()}
        if metadata.get('mimic_code_commit_hash')!=c['cohort']['official_commit']:
            raise ValueError('Official SQL pin differs from the component dataset code metadata')
        report['concept_metadata']=metadata
    outcome_table=c['cohort'].get('outcome_table')
    if outcome_table:
        t=cl.get_table(outcome_table)
        columns={x.name:x.field_type for x in t.schema}
        required={'stay_id','sofa_time','sepsis3'}
        if c['cohort'].get('definition')!='official_precomputed':required.add('specimen')
        if not required.issubset(columns):
            raise ValueError('Outcome table is missing required label columns: '+str(required-set(columns)))
        verification=cl.query(f'''SELECT COUNT(*) AS n, COUNT(DISTINCT SAFE_CAST(stay_id AS INT64)) AS stays
            FROM `{outcome_table}` WHERE sepsis3=TRUE''',
            job_config=bigquery.QueryJobConfig(maximum_bytes_billed=c['bigquery']['maximum_bytes_billed']))
        count=next(iter(verification.result()))
        if count.n != count.stays:
            raise ValueError('Saved outcome table must have one valid row per positive stay')
        report[outcome_table]={'rows':t.num_rows,'modified':str(t.modified),'columns':columns,
                               'positive_stays':count.stays,'verification_job_id':verification.job_id}
    write_json(Path(c['paths']['raw'])/'source_schema.json',report)
    print('Source access verified. Table metadata saved; no clinical data downloaded.',flush=True)
    return report


def extract(c, dry_run=False, cohort_only=False, query_overrides=None):
    cl = client(c)
    root = Path(c['paths']['raw'])
    root.mkdir(parents=True,exist_ok=True)
    manifest_path = root/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'config_id':digest(c),'tables':{}}
    if manifest['config_id'] != digest(c):
        raise ValueError('Raw directory belongs to another config; choose a new versioned directory')
    selected=queries(c) if query_overrides is None else query_overrides
    if cohort_only:selected={'cohort':selected['cohort']}
    for name,sql in selected.items():
        sql_path=root/(name+'.sql')
        sql_path.write_text(sql)
        prior=manifest['tables'].get(name)
        final=root/(name+'.parquet')
        if not dry_run and prior and final.exists():
            if file_hash(final)!=prior['sha256'] or prior['sql_id']!=digest(sql):
                raise ValueError('Existing export differs from manifest: '+name)
            print('Verified existing export:',name,flush=True)
            if name=='cohort':save_stay_labels(root,c)
            continue
        estimate=cl.query(sql,job_config=bigquery.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=query_parameters(c)))
        n=estimate.total_bytes_processed
        print(f'{name}: estimated scan {n/1e9:.3f} GB',flush=True)
        if n>c['bigquery']['maximum_bytes_billed']:
            raise ValueError('Query exceeds configured per-query byte cap: '+name)
        if dry_run:
            continue
        pending=manifest.get('pending',{}).get(name)
        if pending and pending['sql_id']==digest(sql):
            job=cl.get_job(pending['job_id'])
        else:
            job=cl.query(sql,job_config=bigquery.QueryJobConfig(maximum_bytes_billed=c['bigquery']['maximum_bytes_billed'],query_parameters=query_parameters(c)))
            manifest.setdefault('pending',{})[name]={'job_id':job.job_id,'sql_id':digest(sql)}
            write_json(manifest_path,manifest)
        print('Downloading',name,'job',job.job_id,flush=True)
        rows=job.result(page_size=c['bigquery']['page_size'])
        print(name, 'total result rows:', rows.total_rows, flush=True)
        schema=pa.schema([pa.field(x.name,arrow_type(x.field_type)) for x in rows.schema])
        partial=final.with_suffix('.partial.parquet')
        count=0
        # An ordered query forces a single read stream, preserving stay order.
        storage=bigquery_storage.BigQueryReadClient(credentials=cl._credentials)
        batches=iter(rows.to_arrow_iterable(bqstorage_client=storage,max_stream_count=1,max_queue_size=2))
        try:
            first=next(batches,None)
        except Exception as error:
            from google.api_core.exceptions import Forbidden, PermissionDenied
            if not isinstance(error,(Forbidden,PermissionDenied)):
                raise
            print('Storage API unavailable; using REST pagination:',type(error).__name__,flush=True)
            rows=job.result(page_size=c['bigquery']['page_size'])
            batches=(pa.Table.from_pylist([dict(row.items()) for row in page],schema=schema) for page in rows.pages)
            first=next(batches,None)
        import itertools
        with pq.ParquetWriter(partial,schema,compression='zstd') as writer:
            for batch in itertools.chain([] if first is None else [first],batches):
                chunk=pa.Table.from_batches([batch]) if isinstance(batch,pa.RecordBatch) else batch
                chunk=chunk.cast(schema)
                writer.write_table(chunk)
                count+=len(chunk)
                if count//1000000 != (count-len(chunk))//1000000:
                    print(name,count,'/',rows.total_rows,'rows',flush=True)
        storage.transport.close()
        partial.replace(final)
        manifest['tables'][name]={'rows':count,'job_id':job.job_id,
                                 'bytes_processed':job.total_bytes_processed,'bytes_billed':job.total_bytes_billed,
                                 'sql_id':digest(sql),'sha256':file_hash(final)}
        manifest.get('pending',{}).pop(name,None)
        write_json(manifest_path,manifest)
        if name=='cohort':save_stay_labels(root,c)
    return manifest


def save_stay_labels(root,c):
    """Persist unfiltered positive/negative/unknown stay lists before features."""
    import pandas as pd
    from .history_report import label_history_report
    root=Path(root)
    f=pd.read_parquet(root/'cohort.parquet')
    if f.stay_id.isna().any() or f.stay_id.duplicated().any():
        raise ValueError('Label export must have exactly one row per ICU stay')
    partitions={}
    from .reserve import reservation_masks
    reserved, patients = reservation_masks(f,c)
    excluded = reserved | patients
    for name,mask in [('positive_stays',(f.positive==1)&~excluded),
                      ('negative_stays',(f.positive==0)&~excluded),
                      ('unknown_stays',f.positive.isna()&~excluded),
                      ('reserved_stays',reserved),('excluded_patient_stays',patients)]:
        path=root/(name+'.parquet')
        f.loc[mask].to_parquet(path,index=False,compression='zstd')
        partitions[name]={'stays':int(mask.sum()),'file':path.name,'sha256':file_hash(path)}
    write_json(root/'stay_labels_manifest.json',{
        'scope':'All ICU stays before age, LOS, onset, vital and encoder-history exclusions',
        'definition':c['cohort'].get('definition','legacy_reconstruction'),
        'official_commit':c['cohort'].get('official_commit'),
        'outcome_table':c['cohort'].get('outcome_table'),
        'negative_meaning':'No qualifying operational Sepsis-3 episode with SOFA coverage; not clinical adjudication',
        'onset_clock':'qualifying SOFA endtime; infection time retained separately',
        'reservation':c['cohort'].get('reservation'),
        'total_stays':len(f),'partitions':partitions})
    label_history_report(f,root)
    print('Saved all stay labels:',{k:v['stays'] for k,v in partitions.items()},flush=True)


def arrow_type(t):
    return {'INTEGER':pa.int64(),'INT64':pa.int64(),'FLOAT':pa.float64(),'FLOAT64':pa.float64(),
            'BOOLEAN':pa.bool_(),'BOOL':pa.bool_(),'DATETIME':pa.timestamp('us'),
            'TIMESTAMP':pa.timestamp('us',tz='UTC'),'STRING':pa.string(),'DATE':pa.date32()}[t]
