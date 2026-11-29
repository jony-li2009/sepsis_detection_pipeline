"""Apply a verified, expanded code-only update to an existing Kaggle workspace."""
import hashlib
import json
from pathlib import Path
import shutil


def apply_update(source,project):
    source=Path(source);project=Path(project)
    manifest=json.loads((source/'kaggle_ddp_update_manifest.json').read_text())
    if not (project/'pyproject.toml').exists():raise ValueError('Prepare the project workspace first')
    for name,expected in manifest['files'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or path.parts[0] not in ['src','scripts','notebooks']:raise ValueError('Invalid update path')
        file=source/path
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:raise ValueError('Update checksum mismatch: '+name)
    for name in manifest['files']:
        target=project/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,target)
    print('DDP code update applied; existing data and checkpoints preserved. Run the two-GPU --check before training.')
