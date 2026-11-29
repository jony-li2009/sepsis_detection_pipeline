#!/usr/bin/env python3
"""Rebin exported timestamped positive vitals at exact onset-minus-horizon boundaries."""
import argparse
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lookback',type=int,choices=[6,3],default=6)
    args=p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import load_config
    from sepsis_rerun.anchor_dataset import make_positive_histories
    c=load_config('configs/rerun.yaml' if args.lookback==6 else 'configs/lookback_6bins.yaml')
    make_positive_histories(c,Path('data/raw/onset_anchored_v1')/f'lookback{args.lookback}h',
                           Path('data/anchored_inputs')/f'lookback{args.lookback}h')


if __name__=='__main__':main()
