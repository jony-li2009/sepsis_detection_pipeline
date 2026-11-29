#!/usr/bin/env python3
"""Generate no-overlap specialist training and Stage 2 inputs locally."""
import argparse
import json
import os
from pathlib import Path
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lookback', type=int, choices=[6, 3], default=6)
    p.add_argument('--config', help='Explicit rolling-source configuration')
    args = p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import load_config, write_json
    from sepsis_rerun.lead_time import configure_lead_time
    c = load_config(args.config or ('configs/rerun.yaml' if args.lookback == 6 else 'configs/lookback_6bins.yaml'))
    if c['features']['max_encoder_length'] * c['features']['bin_minutes'] != args.lookback * 60:
        raise ValueError('Configuration lookback differs from --lookback')
    c, _ = configure_lead_time(c)
    config_path = Path(f'configs/lead_time_no_overlap_{args.lookback}h.yaml')
    config_path.write_text(yaml.safe_dump(c, sort_keys=False))
    root = Path(c['paths']['processed']); audit = json.loads((root / 'audit.json').read_text())
    import pandas as pd
    rows = []
    for stage in ['stage1', 'stage2']:
        for split, report in audit[stage].items():
            for row in report['per_head']:
                row['raw_window_prevalence'] = row['positive_windows']/(row['positive_windows']+row['negative_windows'])
                row['effective_weight_prevalence'] = row['effective_positive_weight']/(row['effective_positive_weight']+row['effective_negative_weight'])
            rows.extend({'stage': stage, 'split': split, **row} for row in report['per_head'])
    write_json(Path(f'report/lead_time_data_{args.lookback}h.json'), {
        'status': 'generated_and_audited', 'config': str(config_path), 'data_root': str(root),
        'dataset_id': json.loads((root / 'manifest.json').read_text())['dataset_id'],
        'training_started': False, 'test_evaluated': False, **audit})
    pd.DataFrame(rows).to_csv(f'report/lead_time_counts_{args.lookback}h.csv', index=False)
    print('Data:', root, '; config:', config_path, flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == '__main__': main()
