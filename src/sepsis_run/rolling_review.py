"""Evaluate anchored-trained classifiers on the complete rolling risk stream.

The original rolling data have a different sample identity from anchored
training. That bridge is checked explicitly; ordinary checkpoint identity
checks are not disabled. Test inference requires an explicitly locked
validation operating point for this checkpoint and rolling data version.
"""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from .common import digest, file_hash, targets, horizon_validity, write_json
from .evaluate import select_thresholds, clinical_metrics
from .train import Windows, collate, device_for, make_model, load_checkpoint
from .validation_review import loss_values, calibration


class RollingWindows(Windows):
    def __init__(self, root, split, kind, horizons):
        if split not in ['validation', 'test']:
            raise ValueError('Rolling deployment review uses validation or locked test only')
        super().__init__(root, split, kind)
        if self.info.get('positive_history_format'):
            raise ValueError('Rolling review requires the original full-grid source')
        columns = [self.info['horizons'].index(h) for h in horizons]
        self.y = np.asarray(self.y[:, columns])
        self.valid = np.asarray(self.valid[:, columns])
        self.info = dict(self.info, horizons=list(horizons))


def bridge(state, root):
    m = state['metadata']; root = Path(root)
    if m['config']['features'].get('target_protocol') == 'lead_time_specialists':
        raise ValueError('Lead-time specialist heads require band-specific rolling review; cumulative-label review is not applicable')
    if m['kind'] != 'stage1':
        raise ValueError('Current rolling bridge handles vital-only Stage 1')
    pin = m['config']['features'].get('rolling_source_dataset_id')
    norm = m['config']['features'].get('rolling_source_normalization_sha256')
    if not pin or not norm:
        raise ValueError('Checkpoint lacks explicit rolling-source provenance')
    info = json.loads((root / 'manifest.json').read_text())
    if info['dataset_id'] != pin or info['split_id'] != m['split_id']:
        raise ValueError('Rolling data do not match the pinned source and patient split')
    if file_hash(root / 'normalization.json') != norm:
        raise ValueError('Rolling normalization differs from training')
    if json.loads((root / 'preflight.json').read_text())['status'] != 'passed':
        raise ValueError('Rolling source preflight must pass')
    return info


def ordering(scores, valid, horizons):
    order = np.argsort(horizons)
    rows = []
    for a, b in zip(order[:-1], order[1:]):
        selected = valid[:, a] & valid[:, b]
        n = int(selected.sum())
        rows.append({'short_horizon': horizons[a], 'long_horizon': horizons[b],
                     'jointly_eligible_windows': n,
                     'raw_score_decreases': int((scores[selected, b] < scores[selected, a]).sum()),
                     'raw_score_decrease_fraction': float((scores[selected, b] < scores[selected, a]).mean()) if n else None})
    return {'applicable': len(horizons) > 1, 'pairs': rows,
            'interpretation': 'Diagnostic only. Weighted-loss raw scores are not calibrated cumulative probabilities.'}


def review(checkpoint, root, output, split='validation', device='cpu', batch_size=1024,
           locked_validation=None, lock_selection=False):
    checkpoint = Path(checkpoint); root = Path(root); output = Path(output)
    state = load_checkpoint(checkpoint, 'cpu'); m = state['metadata']; source = bridge(state, root)
    horizons = m['info']['horizons']; sha = file_hash(checkpoint)
    key = {'checkpoint_sha256': sha, 'training_dataset_id': m['dataset_id'],
           'rolling_dataset_id': source['dataset_id'], 'split_id': m['split_id'], 'horizons': horizons}
    lock = None
    if split == 'test':
        if lock_selection or locked_validation is None:
            raise ValueError('Test evaluation requires an already locked validation selection')
        lock = json.loads(Path(locked_validation).read_text())
        if lock.get('identity') != key or not lock.get('selection_locked') or lock.get('fit_split') != 'validation':
            raise ValueError('Locked validation selection does not match checkpoint/data')
    elif split != 'validation' or locked_validation is not None:
        raise ValueError('Choose validation review or test with locked validation')
    # All lineage/lock checks happen before constructing a test dataset.
    ds = RollingWindows(root, split, 'stage1', horizons)
    for field in ['features', 'categories', 'min_encoder_length', 'max_encoder_length']:
        if ds.info[field] != m['info'][field]:
            raise ValueError('Rolling model inputs differ from training: ' + field)
    meta = pd.read_parquet(root / 'arrays' / split / 'meta.parquet')
    if not np.array_equal(ds.y, targets(meta, horizons)):
        raise ValueError('Rolling labels disagree with observed onset timestamps')
    if not np.array_equal(ds.valid, horizon_validity(meta, horizons, ds.info['forecast_cutoff'])):
        raise ValueError('Rolling follow-up masks disagree with discharge timestamps')
    if (meta.loc[meta.positive.eq(1), 'prediction_time'] >= meta.loc[meta.positive.eq(1), 'onset_time']).any():
        raise ValueError('Post-onset prediction in rolling source')
    c = copy.deepcopy(m['config']); c['training']['accelerator'] = device
    dev = device_for(c); output.mkdir(parents=True, exist_ok=True)
    identity = dict(key, split=split, device=str(dev), batch_size=batch_size,
                    locked_validation_id=digest(lock) if lock is not None else None)
    complete = output / 'inference.json'; array = output / 'logits.npy'
    if complete.exists():
        old = json.loads(complete.read_text())
        if old['identity'] != identity or file_hash(array) != old['sha256']:
            raise ValueError('Cached rolling evaluation differs')
        logits = np.load(array, mmap_mode='r')
    else:
        model = make_model('stage1', m['info'], m['hyperparameters']).to(dev)
        model.load_state_dict(state['state_dict']); model.eval()
        selected = np.flatnonzero(ds.valid.any(1))
        loader = DataLoader(Subset(ds, selected), batch_size=batch_size, collate_fn=collate, num_workers=0)
        temporary = output / 'logits.partial.npy'
        logits = np.lib.format.open_memmap(temporary, mode='w+', dtype='float32', shape=ds.y.shape)
        logits[:] = np.nan
        with torch.no_grad():
            for step, batch in enumerate(loader, 1):
                x, cat, lengths, _, indices = batch
                z, _ = model(x.to(dev), cat.to(dev), lengths.to(dev))
                logits[indices.numpy()] = z.cpu().numpy()
                if step % 200 == 0 or step == len(loader):
                    print('Rolling', split, 'batch', step, '/', len(loader), flush=True)
        logits.flush(); del logits; temporary.replace(array)
        write_json(complete, {'identity': identity, 'sha256': file_hash(array)})
        logits = np.load(array, mmap_mode='r')
    scores = expit(np.asarray(logits, dtype='float64'))
    thresholds = lock['thresholds'] if lock else select_thresholds(
        ds.y, scores, m['config']['training']['threshold_sensitivity'], ds.valid)
    losses = loss_values(ds.y, logits, ds.valid, m['pos_weight'])
    rows = []; reliability = []
    for j, h in enumerate(horizons):
        eligible = ds.valid[:, j]; y = ds.y[eligible, j]; p = scores[eligible, j]
        alert = p >= thresholds[j]; tp = int((alert & (y == 1)).sum()); fp = int((alert & (y == 0)).sum())
        ece, bins = calibration(y, p)
        rows.append({'split': split, 'horizon_hours': h, **losses[j],
                     'auprc': float(average_precision_score(y, p)), 'auroc': float(roc_auc_score(y, p)),
                     'prevalence': float(y.mean()), 'threshold': thresholds[j],
                     'sensitivity': tp / int(y.sum()), 'precision': tp / (tp + fp) if tp + fp else None,
                     'brier_raw_score': float(np.mean((p - y) ** 2)), 'ece_raw_score': ece,
                     'positive_stays': int(meta.loc[eligible & meta.positive.eq(1).to_numpy(), 'stay_id'].nunique()),
                     'positive_windows': int(y.sum()), 'patients': int(meta.loc[eligible, 'subject_id'].nunique())})
        reliability.extend({'horizon_hours': h, **b} for b in bins)
    pd.DataFrame(rows).to_csv(output / 'per_horizon_metrics.csv', index=False)
    pd.DataFrame(reliability).to_csv(output / 'reliability_bins.csv', index=False)
    clinical_metrics(meta, ds.y, scores, thresholds, horizons, ds.valid).to_csv(output / 'clinical_metrics.csv', index=False)
    write_json(output / 'horizon_ordering.json', ordering(scores, ds.valid, horizons))
    write_json(output / 'review.json', {'identity': key, 'split': split, 'sampling': 'all eligible rolling prediction windows',
                                      'prediction_step_minutes': 30, 'onset_used_as_model_input': False,
                                      'post_first_onset_predictions_excluded': True,
                                      'test_evaluated': split == 'test', 'model_updates': False,
                                      'thresholds_fit_split': 'validation',
                                      'calibration': 'Raw weighted-loss scores; no calibration fitted',
                                      'uncertainty': 'Point estimates; patient-bootstrap CIs remain a final reporting step'})
    if lock_selection:
        new = {'identity': key, 'fit_split': 'validation', 'selection_locked': True, 'thresholds': thresholds}
        path = output / 'locked_selection.json'
        if path.exists() and json.loads(path.read_text()) != new:
            raise ValueError('Existing locked selection differs')
        write_json(path, new)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    return rows
