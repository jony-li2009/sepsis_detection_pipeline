import json
from pathlib import Path

import pandas as pd
import pytest

from sepsis_rerun.common import file_hash, load_config
from sepsis_rerun.reserve import (apply_reservation, assert_primary_isolation,
                                 filter_observations, reserved_stays)
from sepsis_rerun.sql import queries
from test_pipeline import config, synthetic_raw


def setup_reservation(c, path, rows, patients=True):
    pd.DataFrame(rows, columns=['stay_id', 'subject_id']).to_parquet(path, index=False)
    c['cohort'].update(definition='official_precomputed', outcome_table='physionet-data.mimiciv_3_1_derived.sepsis3')
    c['cohort']['reservation'] = {'file': str(path), 'sha256': file_hash(path),
                                'stays': len(rows), 'exclude_other_patient_stays': patients}


def test_pinned_actual_disagreement_list():
    c = load_config('configs/pre_reconstructed_v8/rerun.yaml')
    f = reserved_stays(c)
    assert len(f) == 8396 and f.subject_id.nunique() == 6916
    assert (f.reconstructed_positive == 1).all() and (f.table_positive == 0).all()
    assert not f.model_development_allowed.any()
    sql = queries(c)['cohort']
    assert 'reserved_reconstruction_only' in sql
    assert "WHEN is_reserved_patient THEN" not in sql
    assert sql.index("WHEN is_reserved_stay") < sql.index("WHEN age <")


def test_unresolved_is_neither_label_and_patient_policy_is_configurable(tmp_path):
    c = config(tmp_path)
    setup_reservation(c, tmp_path/'list.parquet', [(11, 1)])
    f = pd.DataFrame({'stay_id': [11, 12, 20], 'subject_id': [1, 1, 2],
                      'positive': [0., 1., 0.], 'label_status': ['negative', 'positive', 'negative'],
                      'onset_time': pd.to_datetime([None, '2020-01-01', None]),
                      'exclusion_reason': ['eligible']*3})
    out = apply_reservation(f, c)
    assert pd.isna(out.positive.iloc[0])
    assert out.exclusion_reason.tolist() == ['reserved_reconstruction_only', 'reserved_patient', 'eligible']
    assert_primary_isolation(out[out.exclusion_reason == 'eligible'], c)
    with pytest.raises(ValueError, match='primary model'):
        assert_primary_isolation(f, c)
    c['cohort']['reservation']['exclude_other_patient_stays'] = False
    out = apply_reservation(f, c)
    assert out.exclusion_reason.iloc[1] == 'eligible'


def test_reserved_list_tampering_rejected(tmp_path):
    c = config(tmp_path)
    path = tmp_path/'list.parquet'
    setup_reservation(c, path, [(11, 1)])
    pd.DataFrame({'stay_id': [12], 'subject_id': [1]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match='checksum'):
        reserved_stays(c)


def test_observations_partition_without_changing_values(tmp_path):
    src = tmp_path/'source.parquet'
    f = pd.DataFrame({'stay_id': [1, 1, 2, 3], 'value': [5., 6., 7., 8.]})
    f.to_parquet(src, index=False)
    a, b = tmp_path/'primary.parquet', tmp_path/'reserved.parquet'
    counts = filter_observations(src, {'primary': (a, {3}), 'reserved': (b, {1})})
    assert counts == {'primary': 1, 'reserved': 2}
    pd.testing.assert_frame_equal(pd.read_parquet(b), f.iloc[:2])
    pd.testing.assert_frame_equal(pd.read_parquet(a), f.iloc[3:].reset_index(drop=True))


def test_reserved_patient_absent_from_splits_and_training_normalization(tmp_path):
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    c = config(tmp_path)
    setup_reservation(c, tmp_path/'list.parquet', [(0, 0)])
    synthetic_raw(c)
    raw = Path(c['paths']['raw']); path = raw/'cohort.parquet'
    f = pd.read_parquet(path)
    f['label_status'] = f.positive.map({0: 'negative', 1: 'positive'})
    f = apply_reservation(f, c); f.to_parquet(path, index=False)
    manifest = json.loads((raw/'manifest.json').read_text())
    manifest['tables']['cohort']['sha256'] = file_hash(path)
    (raw/'manifest.json').write_text(json.dumps(manifest))
    prepare(c); pack(c)
    root = Path(c['paths']['processed'])
    assert 0 not in pd.read_parquet(root/'patient_split.parquet').subject_id.to_list()
    for split in ['train', 'validation', 'test']:
        assert 0 not in pd.read_parquet(root/'arrays'/split/'meta.parquet').subject_id.to_list()
    # Removing the reserved flags must fail before feature engineering or fitting.
    f.loc[f.subject_id == 0, 'exclusion_reason'] = 'eligible'
    f.to_parquet(path, index=False)
    manifest['tables']['cohort']['sha256'] = file_hash(path)
    (raw/'manifest.json').write_text(json.dumps(manifest))
    c['paths']['processed'] = str(tmp_path/'invalid_processed')
    with pytest.raises(ValueError, match='primary model'):
        prepare(c)
