"""Official labels, before any prediction-history exclusions."""
import json
from pathlib import Path
from .common import file_hash


def official_sql(c):
    path=Path(c['cohort']['official_sql'])
    provenance=json.loads(path.with_name('provenance.json').read_text())
    if provenance['commit']!=c['cohort']['official_commit'] or file_hash(path)!=provenance['sha256']:
        raise ValueError('Pinned official SQL does not match its provenance')
    sql=path.read_text().strip().rstrip(';')
    return sql.replace('physionet-data.mimiciv_derived',c['bigquery']['derived'])


def cohort_sql(c):
    from .sql import table
    h,i,d=[table(c['bigquery'][key]) for key in ['hosp','icu','derived']]
    k=c['cohort']
    labels = (f"SELECT * FROM `{k['outcome_table']}` WHERE sepsis3 = TRUE"
              if k.get('definition') == 'official_precomputed' else official_sql(c))
    reserved_cte = reserved_fields = reserved_join = reserved_exclusions = ''
    positive = 'IF(q.sepsis3,1,IF(COALESCE(v.sofa_rows,0)>0,0,NULL))'
    status = "CASE WHEN q.sepsis3 THEN 'positive' WHEN COALESCE(v.sofa_rows,0)>0 THEN 'negative' ELSE 'unknown_no_sofa' END"
    if k.get('reservation'):
        from .reserve import reserved_stays
        held = reserved_stays(c)
        ids = ','.join(str(int(x)) for x in held.stay_id)
        reserved_cte = f"reserved_stays AS (SELECT stay_id FROM UNNEST([{ids}]) AS stay_id),\nreserved_subjects AS (SELECT DISTINCT subject_id FROM `{i}.icustays` JOIN reserved_stays USING(stay_id)),\n"
        reserved_fields = ',r.stay_id IS NOT NULL AS is_reserved_stay,rp.subject_id IS NOT NULL AS is_reserved_patient'
        reserved_join = '\n LEFT JOIN reserved_stays r ON s.stay_id=r.stay_id\n LEFT JOIN reserved_subjects rp ON s.subject_id=rp.subject_id'
        positive = 'IF(r.stay_id IS NOT NULL,NULL,' + positive + ')'
        status = "CASE WHEN r.stay_id IS NOT NULL THEN 'reserved_reconstruction_only' ELSE " + status + ' END'
        reserved_exclusions = "WHEN is_reserved_stay THEN 'reserved_reconstruction_only'\n "
        if k['reservation'].get('exclude_other_patient_stays', False):
            reserved_exclusions += "WHEN is_reserved_patient THEN 'reserved_patient'\n "
    return f"""
WITH official_labels AS ({labels}),
{reserved_cte}\
coverage AS (SELECT stay_id,COUNT(*) AS sofa_rows FROM `{d}.sofa` GROUP BY stay_id),
all_stays AS (
 SELECT s.subject_id,s.hadm_id,s.stay_id,s.intime,s.outtime,
 p.anchor_age+EXTRACT(YEAR FROM s.intime)-p.anchor_year AS age,p.gender,
 p.anchor_year_group,s.first_careunit AS icu_type,a.admission_type,
 q.antibiotic_time,q.culture_time,q.suspected_infection_time,q.sofa_time,
 q.sofa_score,q.respiration,q.coagulation,q.liver,q.cardiovascular,q.cns,q.renal,
 IF(q.sepsis3,q.sofa_time,NULL) AS onset_time,
 {positive} AS positive,
 {status} AS label_status,
 COALESCE(v.sofa_rows,0) AS sofa_rows,
 DATETIME_DIFF(s.outtime,s.intime,SECOND)/3600.0 AS los_hours{reserved_fields}
 FROM `{i}.icustays` s
 LEFT JOIN `{h}.patients` p USING(subject_id)
 LEFT JOIN `{h}.admissions` a USING(subject_id,hadm_id)
 LEFT JOIN official_labels q ON s.stay_id=q.stay_id AND q.sepsis3
 LEFT JOIN coverage v ON s.stay_id=v.stay_id{reserved_join}
), audited AS (
 SELECT *, CASE
 {reserved_exclusions}WHEN intime IS NULL OR outtime IS NULL THEN 'missing_icu_times'
 WHEN age < {int(k['minimum_age'])} THEN 'age'
 WHEN los_hours < {float(k['minimum_los_hours'])} THEN 'short_stay'
 WHEN los_hours > {float(k['maximum_los_hours'])} THEN 'long_stay'
 WHEN age IS NULL OR gender IS NULL OR admission_type IS NULL OR icu_type IS NULL THEN 'demographics'
 WHEN label_status='unknown_no_sofa' THEN 'no_sofa_coverage'
 WHEN onset_time<=intime THEN 'onset_at_or_before_admission'
 WHEN onset_time>outtime THEN 'onset_after_discharge'
 ELSE 'eligible' END AS exclusion_reason
 FROM all_stays
), cohort AS (SELECT * FROM audited WHERE exclusion_reason='eligible')
"""
