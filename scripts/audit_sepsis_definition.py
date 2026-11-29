"""Read-only count audit: official specimen scope versus archived blood-only scope."""
import copy
import json
from pathlib import Path
import pandas as pd
from google.cloud import bigquery
from google.api_core.exceptions import Forbidden, NotFound
from sepsis_rerun.common import load_config, write_json, file_hash
from sepsis_rerun.extract import client, query_parameters
from sepsis_rerun.sql import cohort_cte


def audit():
    config=load_config('configs/rerun_archived_blood.yaml')
    cl=client(config)
    dest=Path('report/sepsis_definition_audit')
    dest.mkdir(parents=True,exist_ok=True)
    rows=[];jobs=[]
    for name,specimens,source in [
        ('official_all_specimens',None,None),
        ('recomputed_blood_only',config['cohort']['sepsis_specimens'],None),
        ('archived_blood_only',config['cohort']['sepsis_specimens'],config['cohort'].get('outcome_table'))]:
        c=copy.deepcopy(config)
        c['cohort']['onset_selection']='infection_first'
        c['cohort']['sepsis_specimens']=specimens
        c['cohort']['outcome_table']=source
        sql=cohort_cte(c)+"""
SELECT
 COUNT(*) AS raw_stays,
 COUNTIF(positive=1) AS positive_before_cohort_exclusions,
 COUNTIF(exclusion_reason='eligible') AS eligible_stays_before_local_vital_checks,
 COUNTIF(exclusion_reason='eligible' AND positive=1) AS eligible_positive_before_local_vital_checks,
 COUNTIF(exclusion_reason='eligible' AND positive=1 AND onset_time>=DATETIME_ADD(intime, INTERVAL 3 HOUR)) AS eligible_positive_onset_at_least_3h,
 COUNTIF(exclusion_reason='eligible' AND positive=1 AND onset_time>=DATETIME_ADD(intime, INTERVAL 6 HOUR)) AS eligible_positive_onset_at_least_6h,
 COUNTIF(positive=1 AND onset_time<=intime) AS positive_onset_at_or_before_admission
FROM audited
"""
        (dest/(name+'.sql')).write_text(sql)
        estimate=cl.query(sql,job_config=bigquery.QueryJobConfig(dry_run=True,use_query_cache=False,query_parameters=query_parameters(c)))
        print(name,'estimated scan GB',estimate.total_bytes_processed/1e9,flush=True)
        if estimate.total_bytes_processed>1000000000:
            raise ValueError('Count audit exceeds 1 GB per-query budget')
        job=cl.query(sql,job_config=bigquery.QueryJobConfig(maximum_bytes_billed=1000000000,query_parameters=query_parameters(c)))
        values=dict(next(iter(job.result())).items())
        rows.append({'definition':name,**values})
        jobs.append({'definition':name,'job_id':job.job_id,'bytes_billed':job.total_bytes_billed})
        print(rows[-1],flush=True)
    # Compare the initial all-specimen earliest-SOFA export without another query.
    raw=Path('data/raw/sepsis_rerun_v2/cohort.parquet')
    if raw.exists():
        f=pd.read_parquet(raw)
        delta=(f.onset_time-f.intime).dt.total_seconds()/3600
        rows.append({'definition':'initial_all_specimens_earliest_sofa','raw_stays':len(f),
                     'positive_before_cohort_exclusions':int(f.positive.sum()),
                     'eligible_stays_before_local_vital_checks':int((f.exclusion_reason=='eligible').sum()),
                     'eligible_positive_before_local_vital_checks':int(((f.exclusion_reason=='eligible')&(f.positive==1)).sum()),
                     'eligible_positive_onset_at_least_3h':int(((f.exclusion_reason=='eligible')&(f.positive==1)&(delta>=3)).sum()),
                     'eligible_positive_onset_at_least_6h':int(((f.exclusion_reason=='eligible')&(f.positive==1)&(delta>=6)).sum()),
                     'positive_onset_at_or_before_admission':int(((f.positive==1)&(delta<=0)).sum())})
    # This is the original user-owned outcome table referenced in archieve/sepsis_data.py.
    old_table='mimic4-sepsis-468620.sepsis3.sepsis3_pos'
    historical={}
    try:
        t=cl.get_table(old_table)
        historical={'table':old_table,'rows':t.num_rows,'modified':str(t.modified),'columns':{x.name:x.field_type for x in t.schema}}
        if 'specimen' in historical['columns']:
            query=f'''SELECT COUNT(*) AS row_count, COUNT(DISTINCT stay_id) AS stays,
                       COUNT(DISTINCT IF(specimen IN UNNEST(@sepsis_specimens),stay_id,NULL)) AS blood_specimen_stays
                       FROM `{old_table}`'''
            job=cl.query(query,job_config=bigquery.QueryJobConfig(maximum_bytes_billed=1000000000,query_parameters=query_parameters(config)))
            historical['counts']=dict(next(iter(job.result())).items())
            jobs.append({'definition':'historical_user_table','job_id':job.job_id,'bytes_billed':job.total_bytes_billed})
            unrestricted=copy.deepcopy(config)
            unrestricted['cohort']['sepsis_specimens']=None
            unrestricted['cohort']['outcome_table']=None
            query=cohort_cte(unrestricted)+f'''
SELECT
 COUNTIF(s.sepsis3) AS sepsis3_true_stays,
 COUNTIF(s.specimen IN UNNEST(@sepsis_specimens) AND s.sepsis3
  AND a.age >= @minimum_age AND a.los_hours BETWEEN @minimum_los AND @maximum_los
  AND a.age IS NOT NULL AND a.gender IS NOT NULL AND a.admission_type IS NOT NULL
  AND a.icu_type IS NOT NULL AND a.sofa_rows > 0
  AND DATETIME(s.sofa_time) > a.intime AND DATETIME(s.sofa_time) <= a.outtime)
  AS historical_eligible_blood_positive,
 COUNTIF(s.specimen IN UNNEST(@sepsis_specimens) AND s.sepsis3
  AND a.age >= @minimum_age AND a.los_hours BETWEEN @minimum_los AND @maximum_los
  AND a.age IS NOT NULL AND a.gender IS NOT NULL AND a.admission_type IS NOT NULL
  AND a.icu_type IS NOT NULL AND a.sofa_rows > 0
  AND DATETIME(s.sofa_time) >= DATETIME_ADD(a.intime, INTERVAL 3 HOUR)
  AND DATETIME(s.sofa_time) <= a.outtime) AS historical_eligible_blood_onset_at_least_3h,
 COUNTIF(e.stay_id IS NULL) AS historical_stays_missing_from_current_selected_events,
 COUNTIF(e.stay_id IS NOT NULL AND e.onset_time != DATETIME(s.sofa_time)) AS onset_mismatches,
 COUNTIF(e.stay_id IS NOT NULL AND e.specimen IS DISTINCT FROM s.specimen) AS specimen_mismatches,
 COUNTIF(e.stay_id IS NOT NULL AND
  (e.specimen IN UNNEST(@sepsis_specimens)) != (s.specimen IN UNNEST(@sepsis_specimens)))
  AS blood_classification_mismatches
FROM `{old_table}` s
JOIN all_stays a ON a.stay_id=SAFE_CAST(s.stay_id AS INT64)
LEFT JOIN selected_event e ON e.stay_id=a.stay_id
'''
            (dest/'historical_comparison.sql').write_text(query)
            parameters=query_parameters(config)+[
                bigquery.ScalarQueryParameter('minimum_age','INT64',config['cohort']['minimum_age']),
                bigquery.ScalarQueryParameter('minimum_los','FLOAT64',config['cohort']['minimum_los_hours']),
                bigquery.ScalarQueryParameter('maximum_los','FLOAT64',config['cohort']['maximum_los_hours'])]
            job=cl.query(query,job_config=bigquery.QueryJobConfig(maximum_bytes_billed=1000000000,query_parameters=parameters))
            historical['comparison']=dict(next(iter(job.result())).items())
            jobs.append({'definition':'historical_comparison','job_id':job.job_id,'bytes_billed':job.total_bytes_billed})
    except (Forbidden,NotFound) as error:
        historical={'table':old_table,'available':False,'reason':type(error).__name__}
    pd.DataFrame(rows).to_csv(dest/'counts.csv',index=False)
    write_json(dest/'audit.json',{'counts':rows,'queries':jobs,'historical_user_table':historical,
                                'config':config,'script_sha256':file_hash(__file__),
                                'scope':'aggregate counts before local grid and vital eligibility; no scientific definition inferred from a desired count'})
    processed=Path(config['paths']['processed'])
    if (processed/'manifest.json').exists():
        frame=pd.read_parquet(processed/'cohort.parquet')
        positive=frame[frame.positive==1]
        write_json(dest/'processed_history_counts.json',{
            'dataset_id':json.loads((processed/'manifest.json').read_text())['dataset_id'],
            'stays':len(frame),'patients':int(frame.subject_id.nunique()),'positive_stays':len(positive),
            'positive_with_at_least_six_grid_bins':int((positive.eligible_bins>=6).sum()),
            'positive_with_onset_at_least_three_hours':int(((positive.onset_time-positive.intime).dt.total_seconds()>=10800).sum()),
            'scope':'admission-aligned storetime grids; sensitivity check, not reconstruction of archived onset-aligned charttime preprocessing'})
    print(json.dumps(historical,indent=2),flush=True)


if __name__=='__main__':audit()
