import hashlib
import json
import re
from pathlib import Path
import yaml

VITALS = ['heart_rate', 'sbp', 'dbp', 'mbp', 'resp', 'spo2', 'temp']
LABS = ['wbc', 'platelet', 'hemoglobin', 'total_bilirubin', 'lactate', 'creatinine']
FIELDS = ['mean_val', 'std_val', 'last_val', 'delta_last', 'count_val', 'measured_flag', 'source_type']
STATIC_CATS = ['gender', 'icu_type', 'admission_type']
SOURCE_CATS = [v+'_source_type' for v in VITALS]
RANGES = dict(zip(VITALS, [(30,220),(40,250),(30,200),(30,250),(4,60),(50,100),(30,45)]))
LAB_RANGES = dict(zip(LABS, [(0,100),(0,1200),(0,20),(0,50),(0,20),(0,20)]))
OFFICIAL_DEFINITIONS = ('official_mimic', 'official_precomputed')


def validate_cohort_config(cohort):
    reservation = cohort.get('reservation')
    if reservation is not None:
        if cohort.get('definition') != 'official_precomputed':
            raise ValueError('Reservation applies to the official precomputed primary definition')
        if not isinstance(reservation,dict) or not reservation.get('file') or not re.fullmatch(r'[0-9a-f]{64}',str(reservation.get('sha256',''))):
            raise ValueError('Reservation needs a pinned local file and SHA256')
        if not isinstance(reservation.get('stays'),int) or reservation['stays']<1 or not isinstance(reservation.get('exclude_other_patient_stays'),bool):
            raise ValueError('Reservation needs a positive count and explicit patient exclusion policy')
    if cohort.get('definition') == 'official_precomputed':
        if not cohort.get('outcome_table') or cohort.get('sepsis_specimens') is not None:
            raise ValueError('Precomputed official labels require an outcome table and all specimens')
    if cohort.get('definition') == 'official_mimic':
        if cohort.get('outcome_table') is not None or cohort.get('sepsis_specimens') is not None:
            raise ValueError('Official phenotype uses the pinned SQL with all specimens; use a separate sensitivity definition')
        if cohort.get('onset_selection') != 'infection_first':
            raise ValueError('Official phenotype preserves infection-first episode ordering')
    outcome_table = cohort.get('outcome_table')
    if outcome_table is not None:
        if not isinstance(outcome_table, str) or not re.fullmatch(r'[A-Za-z0-9_-]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+', outcome_table):
            raise ValueError('cohort.outcome_table must be project.dataset.table or null')
        if cohort.get('onset_selection', 'earliest_sofa') != 'infection_first':
            raise ValueError('A saved outcome table preserves infection_first selection; use null to recompute earliest_sofa')
    specimens = cohort.get('sepsis_specimens')
    if specimens is not None and (
        not isinstance(specimens, list) or not specimens or
        any(not isinstance(x, str) or not x.strip() for x in specimens)
    ):
        raise ValueError('cohort.sepsis_specimens must be a nonempty list of names or null (all specimens)')
    if cohort.get('onset_selection', 'earliest_sofa') not in ['infection_first', 'earliest_sofa']:
        raise ValueError('cohort.onset_selection must be infection_first or earliest_sofa')


def load_config(path):
    with open(path) as f:
        c = yaml.safe_load(f)
    validate_cohort_config(c['cohort'])
    v = c['features']
    if v['bin_minutes'] != 30 or (v['min_prediction_length'],v['max_prediction_length']) != (1,1):
        raise ValueError('Protocol requires 30-minute bins and one prediction step')
    if not 1 <= v['min_encoder_length'] <= v['max_encoder_length']:
        raise ValueError('Encoder lengths must be positive and ordered')
    if v.get('vital_availability','storetime') not in ['charttime','storetime']:
        raise ValueError('vital_availability must be charttime or storetime')
    if v['target_normalizer'] is not None:
        raise ValueError('Binary target normalization must be disabled')
    if v.get('forecast_cutoff','none') not in ['none','icu_discharge','negative_stays_discharge']:
        raise ValueError('forecast_cutoff must be none, icu_discharge or negative_stays_discharge')
    required = v.get('required_history_vitals', [])
    if not isinstance(required, list) or any(x not in VITALS for x in required) or len(set(required)) != len(required):
        raise ValueError('required_history_vitals must list distinct supported vital variables')
    if required and v.get('stage2_sampling') != 'grid':
        raise ValueError('Required history vitals currently require grid-based Stage 2 sampling')
    return c


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + '\n')


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def targets(frame, horizons):
    import numpy as np
    delta = (frame.onset_time - frame.prediction_time).dt.total_seconds() / 3600
    return np.column_stack([((delta > 0) & (delta <= h)).astype('float32') for h in horizons])


def horizon_validity(frame, horizons, cutoff='none'):
    """Known pre-onset trajectories are observed; controls require full follow-up."""
    import numpy as np
    if cutoff == 'none':
        return np.ones((len(frame),len(horizons)),dtype=bool)
    if cutoff not in ['icu_discharge','negative_stays_discharge'] or 'outtime' not in frame:
        raise ValueError('Discharge cutoff requires the ICU outtime metadata')
    remaining=(frame.outtime-frame.prediction_time).dt.total_seconds()/3600
    valid=np.column_stack([(remaining>=h).to_numpy() for h in horizons])
    if cutoff=='negative_stays_discharge':
        if not {'positive','onset_time'}.issubset(frame.columns):
            raise ValueError('Known-onset eligibility requires stay label and onset metadata')
        positive=frame.positive==1
        observed=(frame.onset_time.notna() & (frame.prediction_time<frame.onset_time)
                  & (frame.onset_time<=frame.outtime))
        if (positive & ~observed).any():
            raise ValueError('Positive eligibility requires an observed onset strictly after prediction time')
        valid[positive.to_numpy()]=True
    return valid
