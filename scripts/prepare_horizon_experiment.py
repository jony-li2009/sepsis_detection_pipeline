#!/usr/bin/env python3
"""Prepare a compact train/validation target projection; no GPU or new query needed."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lookback',type=int,choices=[6,3],default=6)
    p.add_argument('--config',help='Explicit rolling-source configuration')
    p.add_argument('--horizons',type=int,nargs='+',default=[1])
    p.add_argument('--sampling',choices=['rolling','onset_anchored','lead_time'],default='rolling')
    args=p.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    from sepsis_rerun.common import load_config
    from sepsis_rerun.horizons import configure_horizons
    c=load_config(args.config or ('configs/rerun.yaml' if args.lookback==6 else 'configs/lookback_6bins.yaml'))
    if c['features']['max_encoder_length'] * c['features']['bin_minutes'] != args.lookback * 60:
        raise ValueError('Configuration lookback differs from --lookback')
    if args.sampling=='onset_anchored':
        from sepsis_rerun.anchor_dataset import configure_anchors
        c,_=configure_anchors(c)
    elif args.sampling=='lead_time':
        from sepsis_rerun.lead_time import configure_lead_time
        c,_=configure_lead_time(c)
    c,suffix=configure_horizons(c,args.horizons)
    root=Path(c['paths']['processed'])
    print('Forecast hours:',args.horizons,'; history hours:',args.lookback,'; projected data:',root)
    print(json.dumps(json.loads((root/'audit.json').read_text()),indent=2))


if __name__=='__main__':main()
