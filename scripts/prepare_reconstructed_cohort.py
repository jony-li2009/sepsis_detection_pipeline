#!/usr/bin/env python3
"""Restore official-query labels and observations; preserve prior patient splits."""
import argparse
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/reconstructed_v8_6h.yaml')
    p.add_argument('--prior-config', default='configs/pre_reconstructed_v8/rerun.yaml')
    p.add_argument('--official-config', default='configs/rerun_official_reconstructed.yaml')
    args = p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import load_config
    from sepsis_rerun.reconstructed_data import restore
    restore(load_config(args.config), load_config(args.prior_config),
            load_config(args.official_config), 'data/reserved/reconstruction_only')


if __name__ == '__main__': main()
