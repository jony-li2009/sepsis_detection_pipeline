import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis_rerun.common import VITALS, file_hash, write_json
from sepsis_rerun.minimum_data import history_presence, array_history_presence


def test_presence_uses_only_bounded_history_and_each_variable():
    flags = np.zeros((30, 7), dtype=bool)
    for j in range(7): flags[j, j] = True
    flags[12, :] = True
    # At six hours all seven have appeared at different times. At 6.5 h the
    # old heart-rate observation is out, but the new measurement counts.
    actual = history_presence(flags, [0, 1, 13, 20], [11, 12, 24, 29])
    assert actual.all(1).tolist() == [True, True, False, False]
    # A later measurement cannot rescue an earlier history; previous stay
    # observations cannot cross the caller-provided boundary at row 20.
    flags[11, 6] = False; flags[6, 6] = False
    assert not history_presence(flags, [0], [11])[0, 6]


def test_filled_values_do_not_count_as_measurements(tmp_path):
    x = np.ones((24, 14), dtype=np.float32)
    x[:, :7] = 0
    x[0, :7] = 1  # Previous stay; cannot rescue second stay.
    np.save(tmp_path/'x.npy', x)
    np.save(tmp_path/'stay_start.npy', np.repeat([0, 12], 12))
    info = {'features': [v+'_measured_flag' for v in VITALS] + VITALS, 'max_encoder_length': 12}
    out = array_history_presence(tmp_path, np.array([11, 23]), info, VITALS)
    assert out.all(1).tolist() == [True, False]


def test_minimum_rule_filters_both_stages_preserves_split_and_reweights(tmp_path, monkeypatch):
    from test_pipeline import config, synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    from sepsis_rerun.lead_time import configure_lead_time
    c = config(tmp_path)
    # Explicit baseline makes this test independent of future default configs.
    c['features'].pop('required_history_vitals', None)
    synthetic_raw(c)
    raw = Path(c['paths']['raw'])
    cohort = pd.read_parquet(raw/'cohort.parquet')
    cohort.loc[cohort.positive.eq(1), 'onset_time'] = pd.Timestamp('2020-01-01 20:00')
    cohort.to_parquet(raw/'cohort.parquet', index=False)
    vitals = pd.read_parquet(raw/'vitals.parquet')
    # Half the stays have temperature only at 6.5 hours. Windows ending at
    # 6 hours and after 12 hours must fail; intervening windows can remain.
    sparse = (vitals.stay_id % 2 == 0) & vitals.variable.eq('temp')
    vitals = vitals[~sparse | vitals.bin_index.eq(13)]
    vitals.to_parquet(raw/'vitals.parquet', index=False)
    manifest = json.loads((raw/'manifest.json').read_text())
    for name in ['cohort', 'vitals']: manifest['tables'][name]['sha256'] = file_hash(raw/(name+'.parquet'))
    write_json(raw/'manifest.json', manifest)
    prepare(c); pack(c)
    stricter = copy.deepcopy(c)
    stricter['paths']['processed'] = str(tmp_path/'strict')
    stricter['features']['required_history_vitals'] = list(VITALS)
    prepare(stricter); pack(stricter)
    baseline = Path(c['paths']['processed']); root = Path(stricter['paths']['processed'])
    pd.testing.assert_frame_equal(pd.read_parquet(baseline/'patient_split.parquet'), pd.read_parquet(root/'patient_split.parquet'))
    for split in ['train', 'validation', 'test']:
        before = pd.read_parquet(baseline/'arrays'/split/'meta.parquet')
        after = pd.read_parquet(root/'arrays'/split/'meta.parquet')
        hours = (before.prediction_time - pd.Timestamp('2020-01-01')).dt.total_seconds()/3600
        expected = before[(before.stay_id % 2 == 1) | hours.between(6.5, 12)]
        assert list(after[['stay_id','prediction_time']].itertuples(index=False, name=None)) == list(expected[['stay_id','prediction_time']].itertuples(index=False, name=None))
    monkeypatch.chdir(tmp_path)
    strict, _ = configure_lead_time(stricter)
    root = Path(strict['paths']['processed'])
    for split in ['train', 'validation']:
        meta = pd.read_parquet(root/'arrays'/split/'meta.parquet')
        events = pd.read_parquet(root/'stage2_inputs'/split/'events.parquet')
        assert set(zip(events.stay_id, events.prediction_time)) <= set(zip(meta.stay_id, meta.prediction_time))
        weights = np.load(root/'arrays'/split/'sample_weights.npy')
        for _, group in meta[meta.positive.eq(1)].groupby(['stay_id', 'sample_horizon_hours']):
            assert np.isclose(weights[group.index].sum(), 1)
        info = json.loads((root/'arrays'/split/'manifest.json').read_text())
        assert info['required_history_vitals'] == VITALS
        idx = np.load(root/'arrays'/split/'prediction_indices.npy')
        assert array_history_presence(root/'arrays'/split, idx, info, VITALS).all()
