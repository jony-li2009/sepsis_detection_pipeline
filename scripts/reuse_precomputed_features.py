"""Reuse verified local observations after extracting the official-table cohort."""
import argparse
from sepsis_rerun.common import load_config
from sepsis_rerun.reuse import reuse_features

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-config',default='configs/rerun_official_reconstructed.yaml')
    p.add_argument('--config',default='configs/pre_reservation/rerun.yaml')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    reuse_features(load_config(args.source_config),load_config(args.config),args.dry_run)
