"""Deterministic per-epoch negative sampling, independently per stay and head."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


POLICY = 'per_stay_head'


class StayHeadPlan:
    """Retain positive rows; uniformly sample one negative row per stay/head.

    Plans carry (source row, head bitmask) pairs to loader workers. Masks are
    epoch-specific; the underlying arrays and validation masks never change.
    """
    def __init__(self, stay_ids, positive, valid, horizons, seed):
        self.stays = np.asarray(stay_ids, dtype=np.int64)
        positive = np.asarray(positive, dtype=bool)
        valid = np.asarray(valid, dtype=bool)
        self.horizons = list(horizons); self.seed = int(seed)
        if valid.shape != (len(self.stays), len(horizons)) or positive.shape != self.stays.shape:
            raise ValueError('Sampling metadata and targets differ')
        if not 0 < len(horizons) < 63: raise ValueError('Unsupported head count')
        self.positive_rows = np.flatnonzero(positive & valid.any(1))
        powers = np.left_shift(np.int64(1), np.arange(len(horizons)))
        self.positive_bits = (valid[self.positive_rows]*powers).sum(1).astype(np.int64)
        self.pools = []; self.negative_counts = []
        for j in range(len(horizons)):
            rows = np.flatnonzero(~positive & valid[:, j])
            rows = rows[np.argsort(self.stays[rows], kind='stable')]
            _, starts, lengths = np.unique(self.stays[rows], return_index=True, return_counts=True)
            self.pools.append((rows, starts, lengths)); self.negative_counts.append(len(starts))
        self.negative_counts = np.asarray(self.negative_counts, dtype=np.float64)

    def epoch(self, epoch):
        rows = [self.positive_rows]; bits = [self.positive_bits]
        for j, (pool, starts, lengths) in enumerate(self.pools):
            # The seed is independent of rank, loader workers and model RNG state.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), int(self.horizons[j])]))
            selected = pool[starts+rng.integers(0, lengths)] if len(starts) else pool
            rows.append(selected); bits.append(np.full(len(selected), 1 << j, dtype=np.int64))
        rows = np.concatenate(rows); bits = np.concatenate(bits)
        unique, inverse = np.unique(rows, return_inverse=True)
        masks = np.zeros(len(unique), dtype=np.int64)
        np.bitwise_or.at(masks, inverse, bits)
        return np.column_stack([unique, masks])

    def metadata(self):
        return {'policy': POLICY, 'version': 1, 'draw': 'uniform within each negative stay/head; resample each epoch',
                'positive_candidate_windows': len(self.positive_rows),
                'negative_targets_per_epoch': self.negative_counts.astype(int).tolist(),
                'duplicate_window_handling': 'union selected-head masks; one input per selected source row',
                'validation_sampling': 'all eligible windows unchanged'}


def training_plan(dataset, c):
    policy = c['training'].get('negative_sampling', 'all_windows')
    if policy == 'all_windows': return None
    if policy != POLICY: raise ValueError('Unknown negative sampling policy')
    if c['features'].get('target_protocol') != 'lead_time_specialists':
        raise ValueError('Per-stay/head sampling requires lead-time specialist targets')
    path = Path(dataset.cache)/'events.parquet' if hasattr(dataset, 'cache') else dataset.root/'meta.parquet'
    meta = pd.read_parquet(path, columns=['stay_id', 'positive'])
    if len(meta) != len(dataset.y): raise ValueError('Sampling metadata row mismatch')
    positive = meta.positive.eq(1).to_numpy()
    if ((dataset.y > 0) & dataset.valid & ~positive[:, None]).any():
        raise ValueError('Negative stay has positive supervision')
    if ((dataset.y == 0) & dataset.valid & positive[:, None]).any():
        raise ValueError('Positive stay has negative supervision')
    return StayHeadPlan(meta.stay_id, positive, dataset.valid, c['features']['horizons_hours'], c['seed'])


def plan_hash(plan):
    return hashlib.sha256(np.ascontiguousarray(plan, dtype='<i8').tobytes()).hexdigest()


def head_mask(bits, heads):
    return (int(bits) & np.left_shift(np.int64(1), np.arange(heads))) != 0
