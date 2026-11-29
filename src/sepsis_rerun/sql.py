"""Read-only StandardSQL; no source tables are modified."""
import re
from .common import OFFICIAL_DEFINITIONS, validate_cohort_config


def table(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+\.[A-Za-z0-9_]+', name):
        raise ValueError('Expected project.dataset identifier')
    return name


def cohort_cte(c):
    b, k = c['bigquery'], c['cohort']
    validate_cohort_config(k)
    if k.get('definition') in OFFICIAL_DEFINITIONS:
        from .phenotype import cohort_sql
        return cohort_sql(c)
    h, i, d = [table(b[x]) for x in ('hosp', 'icu', 'derived')]
    # Retain the prior unrestricted query verbatim for its saved export manifests.
    if k.get('outcome_table') is not None or k.get('sepsis_specimens') is not None or k.get('onset_selection', 'earliest_sofa') != 'earliest_sofa':
        return selected_cohort_cte(c)
    return f"""
WITH qualifying AS (
 SELECT soi.stay_id, MIN(s.endtime) AS onset_time
 FROM `{d}.suspicion_of_infection` soi
 JOIN `{d}.sofa` s ON s.stay_id = soi.stay_id
  AND s.endtime BETWEEN DATETIME_SUB(soi.suspected_infection_time, INTERVAL 48 HOUR)
                        AND DATETIME_ADD(soi.suspected_infection_time, INTERVAL 24 HOUR)
 WHERE soi.suspected_infection = 1 AND s.sofa_24hours >= 2
 GROUP BY soi.stay_id
), coverage AS (
 SELECT stay_id, COUNT(*) AS sofa_rows FROM `{d}.sofa` GROUP BY stay_id
), all_stays AS (
 SELECT s.subject_id, s.hadm_id, s.stay_id, s.intime, s.outtime,
 p.anchor_age + EXTRACT(YEAR FROM s.intime) - p.anchor_year AS age,
 p.gender, s.first_careunit AS icu_type, a.admission_type,
 q.onset_time, IF(q.onset_time IS NOT NULL, 1, 0) AS positive,
 COALESCE(v.sofa_rows,0) AS sofa_rows,
 DATETIME_DIFF(s.outtime,s.intime,SECOND)/3600.0 AS los_hours
 FROM `{i}.icustays` s
 JOIN `{h}.patients` p USING(subject_id)
 LEFT JOIN `{h}.admissions` a USING(subject_id,hadm_id)
 LEFT JOIN qualifying q USING(stay_id)
 LEFT JOIN coverage v USING(stay_id)
), audited AS (
 SELECT *, CASE
 WHEN age < {int(k['minimum_age'])} THEN 'age'
 WHEN los_hours < {float(k['minimum_los_hours'])} THEN 'short_stay'
 WHEN los_hours > {float(k['maximum_los_hours'])} THEN 'long_stay'
 WHEN age IS NULL OR gender IS NULL OR admission_type IS NULL OR icu_type IS NULL THEN 'demographics'
 WHEN {str(k['require_sofa_coverage']).upper()} AND sofa_rows = 0 THEN 'no_sofa_coverage'
 WHEN onset_time <= intime THEN 'onset_at_or_before_admission'
 WHEN onset_time > outtime THEN 'onset_after_discharge'
 ELSE 'eligible' END AS exclusion_reason
 FROM all_stays
), cohort AS (SELECT * FROM audited WHERE exclusion_reason='eligible')
"""


def selected_cohort_cte(c):
    """Choose one qualifying event, then apply the archived specimen restriction.

    Filtering after event selection matters: a later blood-culture episode must
    not replace an earlier selected nonblood episode in infection_first mode.
    """
    k, b = c['cohort'], c['bigquery']
    d = table(b['derived'])
    order = 'soi.suspected_infection_time, soi.antibiotic_time, soi.culture_time, s.endtime'
    if k.get('onset_selection', 'earliest_sofa') == 'earliest_sofa':
        order = 's.endtime, soi.suspected_infection_time, soi.antibiotic_time, soi.culture_time'
    restriction = 'WHERE specimen IN UNNEST(@sepsis_specimens)' if k.get('sepsis_specimens') is not None else ''
    selected = f"""
WITH selected_event AS (
 SELECT soi.stay_id, s.endtime AS onset_time, soi.specimen
 FROM `{d}.suspicion_of_infection` soi
 JOIN `{d}.sofa` s ON s.stay_id = soi.stay_id
  AND s.endtime BETWEEN DATETIME_SUB(soi.suspected_infection_time, INTERVAL 48 HOUR)
                        AND DATETIME_ADD(soi.suspected_infection_time, INTERVAL 24 HOUR)
 WHERE soi.suspected_infection = 1 AND s.sofa_24hours >= 2
 QUALIFY ROW_NUMBER() OVER(PARTITION BY soi.stay_id ORDER BY {order}, soi.specimen) = 1
), qualifying AS (
 SELECT stay_id, onset_time FROM selected_event
 {restriction}
)"""
    if k.get('outcome_table') is not None:
        selected = f"""
WITH selected_event AS (
 SELECT SAFE_CAST(stay_id AS INT64) AS stay_id, DATETIME(sofa_time) AS onset_time, specimen
 FROM `{k['outcome_table']}`
 WHERE sepsis3 = TRUE
), qualifying AS (
 SELECT stay_id, onset_time FROM selected_event
 {restriction}
)"""
    unrestricted = dict(c, cohort=dict(k, outcome_table=None, sepsis_specimens=None, onset_selection='earliest_sofa'))
    original = cohort_cte(unrestricted)
    # Share all demographic, inclusion, and positive/negative cohort rules.
    return selected + original[original.index(', coverage AS ('):]


def queries(c):
    base = cohort_cte(c)
    b = c['bigquery']
    i,h = table(b['icu']),table(b['hosp'])
    clock=c['features'].get('vital_availability','storetime')
    from .common import RANGES
    clipping='CASE variable '+ ' '.join(f"WHEN '{v}' THEN GREATEST({lo},LEAST({hi},value))" for v,(lo,hi) in RANGES.items())+' END'
    time_gate=('AND ce.storetime IS NOT NULL AND ce.charttime <= ce.storetime' if clock=='storetime' else '')
    vitals = base + f"""
, mapped AS (
 SELECT c.stay_id, c.intime, c.outtime, c.onset_time, ce.charttime,
 ce.{clock} AS available_time, ce.storetime,
 CASE
 WHEN itemid=220045 THEN 'heart_rate'
 WHEN itemid IN (220050,225309,220179) THEN 'sbp'
 WHEN itemid IN (220051,225310,220180) THEN 'dbp'
 WHEN itemid IN (220052,225312,220181) THEN 'mbp'
 WHEN itemid IN (224690,220210) THEN 'resp'
 WHEN itemid=220277 THEN 'spo2'
 WHEN itemid IN (223762,223761,226329) THEN 'temp' END AS variable,
 CASE WHEN itemid=223761 THEN (valuenum-32)*5/9 ELSE valuenum END AS value,
 CASE WHEN itemid IN (220179,220180,220181,220210,223762) THEN 2
 WHEN itemid=223761 THEN 3 ELSE 1 END AS source_type
 FROM `{i}.chartevents` ce JOIN cohort c USING(stay_id)
 WHERE itemid IN (220045,220050,225309,220179,220051,225310,220180,
 220052,225312,220181,224690,220210,220277,223762,223761,226329)
 AND valuenum IS NOT NULL {time_gate}
 AND ce.charttime >= c.intime AND ce.charttime <= c.outtime
 AND ce.{clock} >= c.intime AND ce.{clock} <= c.outtime
 AND (c.onset_time IS NULL OR ce.{clock} < c.onset_time)
), assigned AS (
 SELECT * REPLACE({clipping} AS value), GREATEST(1,CAST(CEIL(DATETIME_DIFF(available_time,intime,MICROSECOND)/1800000000.0) AS INT64)) AS bin_index
 FROM mapped
 WHERE value > 0 AND
 CASE variable WHEN 'heart_rate' THEN value < 350
 WHEN 'sbp' THEN value < 400 WHEN 'dbp' THEN value < 300
 WHEN 'mbp' THEN value < 300 WHEN 'resp' THEN value < 100
 WHEN 'spo2' THEN value <= 100 WHEN 'temp' THEN value BETWEEN 10 AND 50 END
), aggregated AS (
 SELECT stay_id, bin_index, variable, source_type,
 AVG(value) AS mean_val, COALESCE(STDDEV_SAMP(value),0) AS std_val,
 ARRAY_AGG(value ORDER BY available_time DESC, charttime DESC, value DESC LIMIT 1)[OFFSET(0)] AS last_val,
 COUNT(*) AS count_val, MAX(available_time) AS max_available_time,
 MAX(charttime) AS max_charttime, MAX(storetime) AS max_storetime,
 COUNTIF(storetime IS NULL) AS missing_storetime_count,
 COUNTIF(storetime < charttime) AS negative_delay_count,
 AVG(DATETIME_DIFF(storetime,charttime,SECOND)/60.0) AS mean_documentation_delay_minutes
 FROM assigned GROUP BY stay_id,bin_index,variable,source_type
)
SELECT * FROM aggregated
QUALIFY ROW_NUMBER() OVER(PARTITION BY stay_id,bin_index,variable ORDER BY source_type)=1
ORDER BY stay_id,bin_index,variable
"""
    labs = base + f"""
SELECT c.subject_id,c.stay_id,le.labevent_id,le.charttime,le.storetime,le.itemid,
CASE le.itemid WHEN 51300 THEN 'wbc' WHEN 51301 THEN 'wbc'
 WHEN 51265 THEN 'platelet' WHEN 51222 THEN 'hemoglobin'
 WHEN 50885 THEN 'total_bilirubin' WHEN 50813 THEN 'lactate'
 WHEN 50912 THEN 'creatinine' END AS variable,
le.valuenum AS value,le.valueuom
FROM `{h}.labevents` le JOIN cohort c
ON le.subject_id=c.subject_id AND le.hadm_id=c.hadm_id
 AND le.storetime BETWEEN DATETIME_SUB(c.intime, INTERVAL {int(c['features']['lab_lookback_hours'])} HOUR) AND c.outtime
WHERE le.itemid IN (51300,51301,51265,51222,50885,50813,50912)
 AND le.valuenum IS NOT NULL
ORDER BY stay_id,storetime,labevent_id
"""
    # Preserve missing storetime and pre-ICU samples separately for the timing audit.
    lab_audit = base + f"""
SELECT c.subject_id,c.stay_id,c.onset_time,le.labevent_id,le.charttime,le.storetime,le.itemid,
CASE le.itemid WHEN 51300 THEN 'wbc' WHEN 51301 THEN 'wbc'
 WHEN 51265 THEN 'platelet' WHEN 51222 THEN 'hemoglobin'
 WHEN 50885 THEN 'total_bilirubin' WHEN 50813 THEN 'lactate'
 WHEN 50912 THEN 'creatinine' END AS variable,
le.valuenum AS value,le.valueuom
FROM `{h}.labevents` le JOIN cohort c
 ON le.subject_id=c.subject_id AND le.hadm_id=c.hadm_id
 AND le.charttime BETWEEN c.intime AND c.outtime
WHERE le.itemid IN (51300,51301,51265,51222,50885,50813,50912)
 AND le.valuenum IS NOT NULL
ORDER BY stay_id,charttime,labevent_id
"""
    return {'cohort':base+'SELECT * FROM audited ORDER BY stay_id',
            'vitals':vitals,'labs':labs,'lab_timing':lab_audit}
