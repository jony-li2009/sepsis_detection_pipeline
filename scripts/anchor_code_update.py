"""Install a checksum-verified exact-anchor code and positive-feature update."""
import hashlib
import json
from pathlib import Path
import shutil


def apply_update(source, project):
    source=Path(source); project=Path(project)
    manifest=json.loads((source/'sepsis_onset_anchored_update_manifest.json').read_text())
    if not (project/'pyproject.toml').is_file():
        raise ValueError('Prepare the original Kaggle project workspace first')
    for name,sha in manifest['files'].items():
        p=Path(name)
        allowed=p.parts[0] in ['src','scripts','notebooks'] or p.parts[:2]==('data','anchored_inputs')
        if p.is_absolute() or '..' in p.parts or not allowed:
            raise ValueError('Invalid update path')
        file=source/p
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
            raise ValueError('Update checksum mismatch: '+name)
    for name in manifest['files']:
        p=Path(name)
        # Expanded Kaggle workspaces symlink all of data/ to read-only input.
        # Install the new feature cache on scratch instead of traversing it.
        target=project/'work/anchored_inputs'/p.relative_to('data/anchored_inputs') if p.parts[:2]==('data','anchored_inputs') else project/p
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,target)
    print('Exact-anchor code and positive histories installed. Prepare using CPU before enabling GPU.')
