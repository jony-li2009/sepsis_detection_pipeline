"""Exact onset-relative positive anchors, independent of control sampling.

Admission-relative aggregates cannot reconstruct shifted bin boundaries. Export
timestamped vital measurements once, then bin them locally for each anchor.
Only development splits are processed; test stays are never queried here.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .common import VITALS, RANGES, digest, file_hash, write_json


def positive_anchors(cohort, horizons, history_hours):
    if not horizons or len(set(horizons)) != len(horizons) or any(h <= 0 for h in horizons):
        raise ValueError('Forecast horizons must be distinct and positive')
    if history_hours <= 0:
        raise ValueError('History must be positive')
    f = cohort[cohort['split'].isin(['train', 'validation']) & cohort.positive.eq(1)].copy()
    if f.stay_id.duplicated().any():
        raise ValueError('Cohort must have one row per stay')
    if (f.onset_time.isna() | (f.onset_time <= f.intime) | (f.onset_time > f.outtime)).any():
        raise ValueError('Positive stays require observed onset within ICU stay')
    rows = []
    for h in horizons:
        z = f.copy()
        z['horizon_hours'] = h
        z['prediction_time'] = z.onset_time - pd.Timedelta(hours=h)
        z['history_start'] = z.prediction_time - pd.Timedelta(hours=history_hours)
        rows.append(z[z.history_start >= z.intime])
    out = pd.concat(rows, ignore_index=True).sort_values(['stay_id', 'horizon_hours']).reset_index(drop=True)
    if out.duplicated(['stay_id', 'horizon_hours']).any():
        raise ValueError('Duplicate positive anchor')
    return out


def anchor_report(cohort, anchors, horizons, history_hours):
    development = cohort[cohort['split'].isin(['train', 'validation']) & cohort.positive.eq(1)]
    duration = (development.onset_time - development.intime).dt.total_seconds()
    rows = []
    for split in ['train', 'validation']:
        for h in horizons:
            f = anchors[(anchors['split'] == split) & (anchors.horizon_hours == h)]
            rows.append({'split': split, 'horizon_hours': h, 'duration_eligible_positive_stays': len(f),
                         'patients': f.subject_id.nunique()})
    return {'sampling': 'one positive anchor per stay per horizon',
            'prediction_time': 'onset_time minus horizon_hours', 'history_hours': history_hours,
            'horizons': list(horizons), 'test_accessed': False,
            'counts_are_before_vital_availability_check': True,
            'development_positive_stays': len(development),
            'onsets_off_admission_relative_30min_grid': int(duration.mod(1800).ne(0).sum()),
            'per_split_horizon': rows}


def event_bounds(anchors):
    f = anchors.groupby('stay_id').agg(subject_id=('subject_id', 'first'), intime=('intime', 'first'),
                                      history_start=('history_start', 'min'), event_end=('prediction_time', 'max'))
    # Include a preceding bin for adjacent-bin delta engineering when available.
    f['event_begin'] = (f.history_start - pd.Timedelta(minutes=30)).where(
        f.history_start - pd.Timedelta(minutes=30) >= f.intime, f.intime)
    return f.reset_index()[['stay_id', 'subject_id', 'event_begin', 'event_end']]


def vital_sql(c):
    from .sql import table
    icu = table(c['bigquery']['icu'])
    clipping = 'CASE variable ' + ' '.join(
        f"WHEN '{v}' THEN GREATEST({lo}, LEAST({hi}, value))" for v, (lo, hi) in RANGES.items()) + ' END'
    return f"""WITH bounds AS (
 SELECT CAST(JSON_VALUE(j, '$.stay_id') AS INT64) AS stay_id,
        DATETIME(JSON_VALUE(j, '$.event_begin')) AS event_begin,
        DATETIME(JSON_VALUE(j, '$.event_end')) AS event_end
 FROM UNNEST(JSON_QUERY_ARRAY(@bounds_json)) j
), mapped AS (
 SELECT ce.stay_id, ce.charttime, ce.storetime,
 CASE WHEN itemid=220045 THEN 'heart_rate'
 WHEN itemid IN (220050,225309,220179) THEN 'sbp'
 WHEN itemid IN (220051,225310,220180) THEN 'dbp'
 WHEN itemid IN (220052,225312,220181) THEN 'mbp'
 WHEN itemid IN (224690,220210) THEN 'resp'
 WHEN itemid=220277 THEN 'spo2'
 WHEN itemid IN (223762,223761,226329) THEN 'temp' END AS variable,
 CASE WHEN itemid=223761 THEN (valuenum-32)*5/9 ELSE valuenum END AS value,
 CASE WHEN itemid IN (220179,220180,220181,220210,223762) THEN 2
 WHEN itemid=223761 THEN 3 ELSE 1 END AS source_type
 FROM `{icu}.chartevents` ce JOIN bounds b USING(stay_id)
 WHERE ce.itemid IN (220045,220050,225309,220179,220051,225310,220180,
 220052,225312,220181,224690,220210,220277,223762,223761,226329)
 AND ce.valuenum IS NOT NULL AND ce.charttime BETWEEN b.event_begin AND b.event_end
)
SELECT * REPLACE({clipping} AS value), charttime AS available_time
FROM mapped WHERE value > 0 AND
 CASE variable WHEN 'heart_rate' THEN value < 350 WHEN 'sbp' THEN value < 400
 WHEN 'dbp' THEN value < 300 WHEN 'mbp' THEN value < 300 WHEN 'resp' THEN value < 100
 WHEN 'spo2' THEN value <= 100 WHEN 'temp' THEN value BETWEEN 10 AND 50 END
ORDER BY stay_id, charttime, variable, source_type, value
"""


def fetch_vitals(c, anchors, root, dry_run=False):
    """Read-only, byte-capped BigQuery export with resumable job identity."""
    from google.cloud import bigquery, bigquery_storage
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .extract import client, arrow_type
    if c['features'].get('vital_availability') != 'charttime':
        raise ValueError('Exact anchor export currently requires charttime availability')
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    bounds = event_bounds(anchors)
    payload = bounds[['stay_id', 'event_begin', 'event_end']].copy()
    for col in ['event_begin', 'event_end']:
        payload[col] = payload[col].dt.strftime('%Y-%m-%d %H:%M:%S.%f')
    bounds_json = payload.to_json(orient='records')
    sql = vital_sql(c)
    identity = digest({'sql': sql, 'bounds': bounds_json, 'source_dataset': c['bigquery']['icu']})
    path = root / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {'export_id': identity}
    if manifest['export_id'] != identity:
        raise ValueError('Existing timestamped export belongs to different anchors')
    final = root / 'vitals.parquet'
    if manifest.get('sha256') and final.exists():
        if file_hash(final) != manifest['sha256']:
            raise ValueError('Timestamped vital export checksum mismatch')
        return manifest
    cl = client(c)
    parameters = [bigquery.ScalarQueryParameter('bounds_json', 'STRING', bounds_json)]
    estimate = cl.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False,
                                                               query_parameters=parameters))
    manifest['estimated_bytes_processed'] = estimate.total_bytes_processed
    manifest['development_positive_stays'] = len(bounds)
    manifest['test_accessed'] = False
    (root / 'vitals.sql').write_text(sql)
    bounds.to_parquet(root / 'bounds.parquet', index=False)
    write_json(path, manifest)
    print(f'Exact-anchor timestamped vitals: estimated scan {estimate.total_bytes_processed / 1e9:.3f} GB', flush=True)
    if estimate.total_bytes_processed > c['bigquery']['maximum_bytes_billed']:
        raise ValueError('Exact-anchor query exceeds configured byte cap')
    if dry_run:
        return manifest
    job = cl.get_job(manifest['pending_job_id']) if manifest.get('pending_job_id') else cl.query(
        sql, job_config=bigquery.QueryJobConfig(query_parameters=parameters,
                                              maximum_bytes_billed=c['bigquery']['maximum_bytes_billed']))
    manifest['pending_job_id'] = job.job_id; write_json(path, manifest)
    rows = job.result(page_size=c['bigquery']['page_size'])
    schema = pa.schema([pa.field(x.name, arrow_type(x.field_type)) for x in rows.schema])
    storage = bigquery_storage.BigQueryReadClient(credentials=cl._credentials)
    partial = root / 'vitals.partial.parquet'
    try:
        with pq.ParquetWriter(partial, schema, compression='zstd') as writer:
            for batch in rows.to_arrow_iterable(bqstorage_client=storage, max_stream_count=1, max_queue_size=2):
                writer.write_table(pa.Table.from_batches([batch]).cast(schema))
    finally:
        storage.transport.close()
    partial.replace(final)
    manifest.update(rows=rows.total_rows, job_id=job.job_id, bytes_processed=job.total_bytes_processed,
                    bytes_billed=job.total_bytes_billed, sha256=file_hash(final))
    manifest.pop('pending_job_id', None); write_json(path, manifest)
    print('Timestamped positive vital export complete:', rows.total_rows, 'rows', flush=True)
    return manifest


def bin_anchor_events(events, anchor, history_hours):
    """Exact (left, right] bins; no measurement after the anchor can enter."""
    end = anchor.prediction_time
    start = end - pd.Timedelta(hours=history_hours)
    previous = start - pd.Timedelta(minutes=30)
    include_previous = previous >= anchor.intime
    begin = previous if include_previous else start
    f = events[(events.available_time <= end) & (events.available_time > begin)].copy()
    # The first admission-relative bin includes measurements exactly at admission.
    if begin == anchor.intime:
        f = events[(events.available_time <= end) & (events.available_time >= begin)].copy()
    seconds = (f.available_time - begin).dt.total_seconds()
    f['bin_index'] = np.maximum(1, np.ceil(seconds / 1800).astype('int64'))
    f = f.sort_values(['available_time', 'charttime', 'value'])
    keys = ['bin_index', 'variable', 'source_type']
    g = f.groupby(keys).agg(mean_val=('value', 'mean'), std_val=('value', 'std'),
                             last_val=('value', 'last'), count_val=('value', 'size'),
                             max_available_time=('available_time', 'max'), max_charttime=('charttime', 'max'))
    g['std_val'] = g.std_val.fillna(0)
    g = g.reset_index().sort_values(keys).drop_duplicates(['bin_index', 'variable'], keep='first')
    g['stay_id'] = anchor.stay_id
    from .prepare import grid_stay
    # A synthetic origin controls bin edges only; elapsed time remains ICU-relative.
    stay = anchor._asdict() if hasattr(anchor, '_asdict') else anchor.to_dict()
    stay.update(intime=begin, outtime=end)
    from types import SimpleNamespace
    c = {'features': {'horizons_hours': [int(anchor.horizon_hours)], 'forecast_cutoff': 'none'}}
    grid = grid_stay(SimpleNamespace(**stay), g, c)
    grid['elapsed_hours'] = (grid.prediction_time - anchor.intime).dt.total_seconds() / 3600
    grid['outtime'] = anchor.outtime
    grid = grid.iloc[1:] if include_previous else grid
    bins = round(history_hours * 2)
    if len(grid) != bins or grid.prediction_time.iloc[-1] != end:
        raise ValueError('Exact anchor history has incorrect boundaries')
    if (grid.prediction_time > end).any() or end >= anchor.onset_time:
        raise ValueError('Future observation entered exact positive history')
    return grid.reset_index(drop=True)
