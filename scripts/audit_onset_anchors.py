#!/usr/bin/env python3
"""Audit one exact positive anchor per development stay/horizon, optionally export vitals."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lookback', type=int, choices=[6, 3], default=6)
    p.add_argument('--horizons', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 8, 10, 12])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--export-vitals', action='store_true')
    args = p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import load_config, write_json, file_hash
    from sepsis_rerun.anchors import positive_anchors, anchor_report, fetch_vitals
    c = load_config('configs/rerun.yaml' if args.lookback == 6 else 'configs/lookback_6bins.yaml')
    source = Path(c['paths']['processed'])
    cohort = pd.read_parquet(source / 'cohort.parquet')
    anchors = positive_anchors(cohort, args.horizons, args.lookback)
    root = Path('data/raw/onset_anchored_v1') / f'lookback{args.lookback}h'
    root.mkdir(parents=True, exist_ok=True)
    anchors.to_parquet(root / 'positive_anchors.parquet', index=False)
    report = anchor_report(cohort, anchors, args.horizons, args.lookback)
    report.update(source_dataset_id=json.loads((source / 'manifest.json').read_text())['dataset_id'],
                  source_cohort_sha256=file_hash(source / 'cohort.parquet'),
                  negative_sampling='all eligible rolling windows from negative stays', training_ready=False)
    write_json(root / 'anchor_audit.json', report)
    write_json(f'report/onset_anchor_audit_{args.lookback}h.json', report)
    print(json.dumps(report, indent=2))
    if args.dry_run or args.export_vitals:
        fetch_vitals(c, anchors, root, dry_run=not args.export_vitals)


if __name__ == '__main__':
    main()
