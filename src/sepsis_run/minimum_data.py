"""Causal minimum-data checks using actual observation flags, never filled values."""
import numpy as np


def history_presence(observed, left, right):
    """Presence for inclusive row bounds; callers clamp left at the stay boundary."""
    observed = np.asarray(observed, dtype=bool)
    left = np.asarray(left, dtype=np.int64); right = np.asarray(right, dtype=np.int64)
    if observed.ndim != 2 or left.shape != right.shape or left.ndim != 1:
        raise ValueError('Expected observation matrix and matching history bounds')
    if ((left < 0) | (right < left) | (right >= len(observed))).any():
        raise ValueError('Invalid history bounds')
    present = np.empty((len(left), observed.shape[1]), dtype=bool)
    for j in range(observed.shape[1]):
        prefix = np.r_[0, np.cumsum(observed[:, j], dtype=np.int64)]
        present[:, j] = prefix[right + 1] > prefix[left]
    return present


def array_history_presence(root, indices, info, vitals):
    """Inspect unfilled measured flags in packed rolling features."""
    from pathlib import Path
    root = Path(root)
    starts = np.load(root/'stay_start.npy', mmap_mode='r')
    x = np.load(root/'x.npy', mmap_mode='r')
    columns = [info['features'].index(v + '_measured_flag') for v in vitals]
    left = np.maximum(starts[indices], indices - info['max_encoder_length'] + 1)
    return history_presence(x[:, columns] > 0, left, indices)
