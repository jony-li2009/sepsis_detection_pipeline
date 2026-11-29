#!/usr/bin/env python3
"""Review a Stage 1 checkpoint on rolling validation; test requires locked selection."""
import argparse
import os
from pathlib import Path
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--rolling-data-root',default='data/processed/sepsis_rerun_v7_known_onset_charttime')
    p.add_argument('--output',required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--locked-validation',help='locked_selection.json from an explicitly locked validation checkpoint')
    p.add_argument('--lock-selection',action='store_true',help='Explicitly freeze this validation checkpoint and its alert thresholds')
    a=p.parse_args()
    if min(a.batch_size,a.threads)<1:p.error('Numeric settings must be positive')
    if a.split=='test' and (a.lock_selection or not a.locked_validation):p.error('Test requires --locked-validation; lock checkpoint selection on validation first')
    os.chdir(Path(__file__).resolve().parents[1])
    import torch
    from sepsis_rerun.rolling_review import review
    torch.set_num_threads(a.threads)
    review(a.checkpoint,a.rolling_data_root,a.output,a.split,a.device,a.batch_size,
           a.locked_validation,a.lock_selection)


if __name__=='__main__':main()
