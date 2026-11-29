#!/usr/bin/env python3
"""Inspect cached Stage 1 validation scores without training or reading test arrays."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def main():
    run = Path('runs/kgddp6h-stage1-main')
    output = Path('artifacts/kaggle_stage1_validation')
    metadata = json.loads((run / 'run.json').read_text())
    root = Path(metadata['config']['paths']['processed']) / 'arrays/validation'
    y = np.load(root / 'y.npy', mmap_mode='r')
    valid = np.load(root / 'valid.npy', mmap_mode='r')
    meta = pd.read_parquet(root / 'meta.parquet')
    logits = np.load(output / 'epoch_003/validation/logits.npy', mmap_mode='r')
    cache = json.loads((output / 'epoch_003/validation/complete.json').read_text())
    assert cache['identity']['dataset_id'] == metadata['dataset_id']
    assert cache['identity']['split_id'] == metadata['split_id']
    assert cache['identity']['split'] == 'validation'
    metrics = pd.read_csv(output / 'per_horizon_metrics.csv')
    info = json.loads((root / 'manifest.json').read_text())
    x = np.load(root / 'x.npy', mmap_mode='r')
    prediction_indices = np.load(root / 'prediction_indices.npy', mmap_mode='r')
    elapsed_score = -np.asarray(x[prediction_indices, info['features'].index('elapsed_hours')], dtype=np.float64)
    operating = []
    alarms = []
    exposures = []
    elapsed_baseline = []
    for j, horizon in enumerate(metadata['info']['horizons']):
        selected = valid[:, j]
        frame = meta.loc[selected].copy().reset_index(drop=True)
        target = np.asarray(y[selected, j])
        score = expit(np.asarray(logits[selected, j], dtype=np.float64))
        positive_stay_count = frame.loc[frame.positive.eq(1), 'stay_id'].nunique()
        precision, recall, thresholds = precision_recall_curve(target, score)
        reference = metrics.loc[(metrics.epoch == 3) & (metrics.horizon_hours == horizon)].iloc[0]
        elapsed_baseline.append({'horizon_hours': horizon, 'window_prevalence': float(target.mean()),
                                'elapsed_only_auprc': float(average_precision_score(target, elapsed_score[selected])),
                                'elapsed_only_auroc': float(roc_auc_score(target, elapsed_score[selected])),
                                'tft_auprc': reference.auprc, 'tft_auroc': reference.auroc})
        for requested in [.8, .5, .2]:
            candidates = np.flatnonzero(recall[:-1] >= requested)
            threshold = float(thresholds[candidates[-1]])
            alert = score >= threshold
            tp = int(np.sum(alert & (target == 1)))
            fp = int(np.sum(alert & (target == 0)))
            neg = int(np.sum(target == 0))
            operating.append({'horizon_hours': horizon, 'requested_window_sensitivity': requested,
                              'threshold': threshold, 'window_sensitivity': tp / int(target.sum()),
                              'window_precision': tp / (tp + fp), 'false_positive_windows': fp,
                              'true_positive_windows': tp, 'false_positive_rate': fp / neg,
                              'event_sensitivity': len(np.unique(frame.stay_id.to_numpy()[alert & (target == 1)])) / positive_stay_count,
                              'alerted_fraction': float(alert.mean())})
        threshold = metrics.loc[(metrics.epoch == 3) & (metrics.horizon_hours == horizon),
                                'validation_fitted_threshold'].iloc[0]
        frame['alert'] = score >= threshold
        frame['target'] = target
        frame = frame.sort_values(['stay_id', 'prediction_time'])
        same_stay = frame.stay_id.eq(frame.stay_id.shift())
        contiguous = frame.prediction_time.diff().eq(pd.Timedelta(minutes=30)) & same_stay
        new_alert = frame.alert & ~(frame.alert.shift(fill_value=False) & contiguous)
        positive = frame.positive.eq(1)
        hits = frame.alert & frame.target.eq(1)
        false_start = new_alert & frame.target.eq(0)
        negative = ~positive
        positive_stays = int(frame.loc[positive, 'stay_id'].nunique())
        detected = int(frame.loc[hits, 'stay_id'].nunique())
        alarms.append({'horizon_hours': horizon, 'positive_stays': positive_stays,
                       'detected_positive_stays': detected, 'event_sensitivity': detected / positive_stays,
                       'negative_stays': int(frame.loc[negative, 'stay_id'].nunique()),
                       'negative_stays_ever_alerted': int(frame.loc[negative & frame.alert, 'stay_id'].nunique()),
                       'false_alert_episode_starts': int(false_start.sum()),
                       'false_episode_starts_per_eligible_day': int(false_start.sum()) / (len(frame) / 48),
                       'false_positive_windows_in_negative_stays': int((frame.alert & negative).sum()),
                       'false_positive_windows_in_positive_stays': int((frame.alert & positive & frame.target.eq(0)).sum())})
        counts = frame.groupby('stay_id').size().sort_values(ascending=False)
        longest = counts.index[:int(np.ceil(len(counts) * .1))]
        long = frame.stay_id.isin(longest)
        exposures.append({'horizon_hours': horizon, 'longest_10pct_stays_window_fraction': float(long.mean()),
                          'longest_10pct_stays_false_window_fraction': float((frame.alert & frame.target.eq(0) & long).sum() / (frame.alert & frame.target.eq(0)).sum()),
                          'positive_stay_median_eligible_windows': float(frame.loc[positive].groupby('stay_id').size().median()),
                          'negative_stay_median_eligible_windows': float(frame.loc[negative].groupby('stay_id').size().median())})
    pd.DataFrame(operating).to_csv(output / 'operating_point_diagnostics.csv', index=False)
    pd.DataFrame(alarms).to_csv(output / 'alert_diagnostics.csv', index=False)
    pd.DataFrame(exposures).to_csv(output / 'exposure_diagnostics.csv', index=False)
    pd.DataFrame(elapsed_baseline).to_csv(output / 'elapsed_time_diagnostic.csv', index=False)
    record = {'checkpoint': 'epoch_003.pt', 'split': 'validation', 'test_accessed': False,
              'new_training': False, 'thresholds': 'Fitted and assessed on validation; diagnostic point estimates',
              'event_sensitivity': 'Positive stays with any alert on a true-positive target window / eligible positive stays',
              'false_episodes': 'Threshold upcrossings with target zero at episode start; missing grid bins break episodes; no alert suppression',
              'day_denominator': 'Number of horizon-eligible 30-minute windows / 48; excludes history warm-up and horizon-ineligible discharge tails',
              'elapsed_baseline': 'Exploratory untrained score equal to negative standardized time since ICU admission; available at prediction; no fitted baseline model or independent validation of this diagnostic',
              'exposure_groups': 'Retrospective ranking by number of eligible windows per stay; not an additional cohort filter'}
    (output / 'performance_diagnostics.json').write_text(json.dumps(record, indent=2) + '\n')
    print('SIX-HOUR OPERATING POINTS')
    print(pd.DataFrame(operating).query('horizon_hours == 6').to_string(index=False))
    print('SIX-HOUR ALARM DIAGNOSTICS')
    print(pd.DataFrame(alarms).query('horizon_hours == 6').to_string(index=False))
    print('SIX-HOUR EXPOSURE DIAGNOSTICS')
    print(pd.DataFrame(exposures).query('horizon_hours == 6').to_string(index=False))


if __name__ == '__main__':
    main()
