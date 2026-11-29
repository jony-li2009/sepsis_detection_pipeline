"""Build isolated primary and reserved datasets from verified existing local exports."""
import argparse
from sepsis_rerun.common import load_config
from sepsis_rerun.reserve import materialize_reserved_version

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='configs/pre_reservation/rerun.yaml')
    parser.add_argument('--config', default='configs/rerun.yaml')
    parser.add_argument('--reserved-output', default='data/reserved/reconstruction_only')
    args = parser.parse_args()
    materialize_reserved_version(load_config(args.source), load_config(args.config), args.reserved_output)
