"""Compare updated suspected-infection code against versioned BigQuery labels."""
import argparse
import json
import subprocess
from pathlib import Path
from google.cloud import bigquery
from sepsis_rerun.common import load_config,file_hash,write_json
from sepsis_rerun.extract import client


def audit(execute=False):
    c=load_config('configs/rerun.yaml');derived=c['bigquery']['derived'];hosp=c['bigquery']['hosp']
    repo=Path('mimic-code');source=repo/'mimic-iv/concepts/sepsis/suspicion_of_infection.sql'
    suspicion=source.read_text().strip().rstrip(';').replace('physionet-data.mimiciv_derived',derived).replace('physionet-data.mimiciv_hosp',hosp)
    sepsis=(repo/'mimic-iv/concepts/sepsis/sepsis3.sql').read_text().strip().rstrip(';').replace('physionet-data.mimiciv_derived',derived)
    latest=sepsis.replace('`'+derived+'.suspicion_of_infection`','latest_suspicion')
    sql=f'''WITH latest_suspicion AS ({suspicion}),
        recomputed_existing AS ({sepsis}), recomputed_latest AS ({latest}),
        old_positive AS (SELECT stay_id,sofa_time FROM recomputed_existing WHERE sepsis3),
        new_positive AS (SELECT stay_id,sofa_time FROM recomputed_latest WHERE sepsis3),
        materialized AS (SELECT stay_id,sofa_time FROM `{c['cohort']['outcome_table']}` WHERE sepsis3)
    SELECT
        COUNTIF(o.stay_id IS NOT NULL) AS reconstructed_existing_positives,
        COUNTIF(n.stay_id IS NOT NULL) AS reconstructed_latest_positives,
        COUNTIF(m.stay_id IS NOT NULL) AS materialized_positives,
        COUNTIF(o.stay_id IS NOT NULL AND n.stay_id IS NOT NULL) AS existing_latest_both,
        COUNTIF(o.stay_id IS NOT NULL AND n.stay_id IS NULL) AS existing_only,
        COUNTIF(o.stay_id IS NULL AND n.stay_id IS NOT NULL) AS latest_only,
        COUNTIF(o.stay_id IS NOT NULL AND n.stay_id IS NOT NULL AND o.sofa_time!=n.sofa_time) AS existing_latest_onset_changes,
        COUNTIF(m.stay_id IS NOT NULL AND n.stay_id IS NOT NULL) AS materialized_latest_both,
        COUNTIF(m.stay_id IS NOT NULL AND n.stay_id IS NULL) AS materialized_only,
        COUNTIF(m.stay_id IS NULL AND n.stay_id IS NOT NULL) AS latest_not_materialized,
        COUNTIF(m.stay_id IS NOT NULL AND n.stay_id IS NOT NULL AND m.sofa_time!=n.sofa_time) AS materialized_latest_onset_changes
    FROM old_positive o FULL OUTER JOIN new_positive n USING(stay_id)
    FULL OUTER JOIN materialized m USING(stay_id)'''
    dest=Path('report');query_path=dest/'mimic_recent_code_comparison.sql';query_path.write_text(sql)
    cl=client(c)
    estimate=cl.query(sql,job_config=bigquery.QueryJobConfig(dry_run=True,use_query_cache=False))
    result={'scope':'Aggregate label/onset comparison only; primary labels and training datasets unchanged',
        'clone_head':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
        'suspicion_sql_sha256':file_hash(source),'sepsis_sql_sha256':file_hash(repo/'mimic-iv/concepts/sepsis/sepsis3.sql'),
        'sql_file':str(query_path),'sql_sha256':file_hash(query_path),
        'estimated_bytes':estimate.total_bytes_processed,'maximum_bytes_billed':2000000000,
        'sources':{}}
    for ident in [derived+'.antibiotic',derived+'.sofa',derived+'.suspicion_of_infection',derived+'.sepsis3',hosp+'.microbiologyevents']:
        table=cl.get_table(ident)
        result['sources'][ident]={'rows':table.num_rows,'modified':str(table.modified)}
    print('Estimated scan GB:',estimate.total_bytes_processed/1e9,flush=True)
    write_json(dest/'mimic_recent_code_comparison.json',result)
    if estimate.total_bytes_processed>result['maximum_bytes_billed']:raise ValueError('Comparison exceeds 2 GB scan cap')
    if not execute:return result
    job=cl.query(sql,job_config=bigquery.QueryJobConfig(maximum_bytes_billed=result['maximum_bytes_billed'],use_query_cache=False))
    result['job_id']=job.job_id;write_json(dest/'mimic_recent_code_comparison.json',result)
    print('Comparison job:',job.job_id,flush=True)
    result['counts']=dict(next(iter(job.result())).items())
    result['bytes_billed']=job.total_bytes_billed;result['cache_hit']=job.cache_hit
    write_json(dest/'mimic_recent_code_comparison.json',result)
    print(json.dumps(result['counts'],indent=2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true')
    audit(p.parse_args().execute)
