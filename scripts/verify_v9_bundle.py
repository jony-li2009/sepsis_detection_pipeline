#!/usr/bin/env python3
"""Verify the v9 training inputs with Python's standard library before setup."""
import hashlib
import json
from pathlib import Path


def verify(root):
    root = Path(root)
    manifest = json.loads((root/'sepsis_v9_bundle_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe manifest path: '+name)
        digest = hashlib.sha256()
        with (root/relative).open('rb') as f:
            for chunk in iter(lambda: f.read(1048576), b''): digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError('Bundled file checksum mismatch: '+name)
    source = root/manifest['rolling_feature_root']
    info = json.loads((source/'manifest.json').read_text())
    if info['dataset_id'] != manifest['source_dataset_id']:
        raise ValueError('Wrong source dataset')
    print('Verified', len(manifest['files']), 'files; v9 minimum-vital data is ready for CPU target preparation.', flush=True)
    return manifest


if __name__ == '__main__': verify(Path(__file__).resolve().parents[1])
