import json
from pathlib import Path
import numpy as np
import pytest
import torch
from sepsis_rerun.common import file_hash
from sepsis_rerun.horizons import configure_horizons


def prepared(tmp_path):
    from test_pipeline import config, synthetic_raw
    from sepsis_rerun.prepare import prepare, preflight
    from sepsis_rerun.arrays import pack
    c = config(tmp_path)
    synthetic_raw(c); prepare(c); pack(c); preflight(c)
    return c


def test_projection_preserves_history_split_and_targets_without_test_access(tmp_path, monkeypatch):
    c = prepared(tmp_path); source = Path(c['paths']['processed'])
    checksums = {s: file_hash(source / 'arrays' / s / 'y.npy') for s in ['train', 'validation']}
    original = np.load
    def guard(path, *args, **kwargs):
        assert 'test' not in Path(path).parts, 'Projection read test arrays'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(np, 'load', guard)
    monkeypatch.chdir(tmp_path)
    projected, suffix = configure_horizons(c, [1])
    root = Path(projected['paths']['processed'])
    assert suffix == '-forecast1h' and c['features']['horizons_hours'] != [1]
    assert projected['features']['horizons_hours'] == [1]
    assert not (root / 'arrays/test').exists()
    old = json.loads((source / 'manifest.json').read_text())
    new = json.loads((root / 'manifest.json').read_text())
    assert new['dataset_id'] != old['dataset_id'] and new['split_id'] == old['split_id']
    for s in ['train', 'validation']:
        assert file_hash(source / 'arrays' / s / 'y.npy') == checksums[s]
        assert np.array_equal(np.load(root / 'arrays' / s / 'y.npy'), np.load(source / 'arrays' / s / 'y.npy')[:, [0]])
        assert np.array_equal(np.load(root / 'arrays' / s / 'valid.npy'), np.load(source / 'arrays' / s / 'valid.npy')[:, [0]])
        for name in ['x.npy', 'cat.npy', 'stay_start.npy', 'prediction_indices.npy', 'meta.parquet']:
            assert (root / 'arrays' / s / name).resolve() == (source / 'arrays' / s / name).resolve()
    configure_horizons(c, [1])  # Verified reuse.
    target = root / 'arrays/train/y.npy'
    data = np.load(target).copy(); data[0, 0] = 1 - data[0, 0]; np.save(target, data)
    with pytest.raises(ValueError, match='checksum mismatch'):
        configure_horizons(c, [1])


def test_timestamp_label_corruption_is_rejected(tmp_path, monkeypatch):
    c = prepared(tmp_path); source = Path(c['paths']['processed'])
    target = source / 'arrays/train/y.npy'
    y = np.load(target).copy(); y[0, 0] = 1 - y[0, 0]; np.save(target, y)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='timestamps'):
        configure_horizons(c, [1])
    assert not (Path('work/horizon_datasets') / (source.name + '-forecast1h')).exists()
    for h in [[1, 1], [7], []]:
        with pytest.raises(ValueError, match='distinct forecast horizons'):
            configure_horizons(c, h)


def test_single_output_tft_trains_saves_and_predicts(tmp_path, monkeypatch):
    from sepsis_rerun.train import train, predict, load_checkpoint, Windows, class_counts
    c = prepared(tmp_path); monkeypatch.chdir(tmp_path)
    c, _ = configure_horizons(c, [1])
    torch.set_num_threads(2)
    run = train(c, 'stage1', 'single-hour')
    state = load_checkpoint(run / 'epoch_001.pt', 'cpu')
    assert state['metadata']['info']['horizons'] == [1]
    ds = Windows(c['paths']['processed'], 'train', 'stage1')
    pos, neg = class_counts(ds)
    assert state['metadata']['pos_weight'] == (neg / pos).tolist()
    p = predict(c, run / 'best.pt', 'validation')
    assert p.ndim == 2 and p.shape[1] == 1 and np.isfinite(p).all()
    assert len(json.loads((run / 'thresholds.json').read_text())['thresholds']) == 1


def one_hour_ddp_worker(rank, rendezvous, c):
    import torch.distributed as dist
    from sepsis_rerun.distributed import train
    from sepsis_rerun.train import set_seed
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=2,
                            timeout=__import__('datetime').timedelta(seconds=45))
    try:
        set_seed(c['seed'])
        from unittest.mock import patch
        exists=Path.exists
        def rank_zero_decides(path):
            if rank!=0 and path.name=='run.json':
                raise AssertionError('Resume branch must be decided by rank zero and broadcast')
            return exists(path)
        with patch.object(Path,'exists',rank_zero_decides):
            run = train(c, 'stage1', 'one-hour-ddp', torch.device('cpu'), early_stopping=False)
        state = torch.load(run / 'last.pt', weights_only=False)
        assert state['metadata']['info']['horizons'] == [1]
        assert len(state['metadata']['pos_weight']) == 1
        assert len(state['rng_by_rank']) == 2
        assert not state['early_stopping']
    finally:
        dist.destroy_process_group()


def test_single_output_tft_ddp_and_spawned_workers(tmp_path, monkeypatch):
    from sepsis_rerun.train import Windows, make_model, validation_score, collate
    project = Path.cwd()
    c = prepared(tmp_path)
    monkeypatch.chdir(tmp_path)
    c, _ = configure_horizons(c, [1])
    c['paths']['processed'] = str(Path(c['paths']['processed']).resolve())
    c['training'].update(num_workers=1, strategy='ddp', distributed_world_size=2)
    monkeypatch.chdir(project)
    torch.multiprocessing.spawn(one_hour_ddp_worker,
                                args=(str(tmp_path / 'single_horizon_rendezvous'), c),
                                nprocs=2, join=True)
    state = torch.load(Path(c['paths']['runs']) / 'one-hour-ddp/last.pt', weights_only=False)
    ds = Windows(c['paths']['processed'], 'validation', 'stage1')
    model = make_model('stage1', ds.info, c['training'])
    model.load_state_dict(state['state_dict'])
    rows = np.flatnonzero(ds.valid.any(1))
    data = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, rows),
                                      batch_size=c['training']['batch_size'], collate_fn=collate)
    reference = validation_score(model, data, 'stage1', torch.device('cpu'), ds.valid)
    assert state['validation_balanced_bce'] == pytest.approx(reference, abs=1e-6)
