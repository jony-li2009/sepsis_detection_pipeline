import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def copy_script(tmp_path,name):
    target=tmp_path/'scripts'/name
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(Path('scripts')/name,target)
    return target


def test_lightning_requires_cuda_before_training(tmp_path):
    launcher=copy_script(tmp_path,'run_lightning.sh')
    fake=tmp_path/'fake_python'
    fake.write_text(f'#!{sys.executable}\nimport sys\nassert sys.argv[1:]==["-"]\nraise SystemExit(9)\n')
    fake.chmod(0o755)
    result=subprocess.run(['bash',str(launcher)],env={**os.environ,'LIGHTNING_TRAIN_PYTHON':str(fake)},capture_output=True,text=True)
    assert result.returncode==9
    assert not (tmp_path/'runs').exists()


def test_lightning_launcher_help_and_defaults(tmp_path):
    launcher=copy_script(tmp_path,'run_lightning.sh')
    fake=tmp_path/'fake_python';log=tmp_path/'arguments.json'
    fake.write_text(f'#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\nPath({str(log)!r}).write_text(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    subprocess.run(['bash',str(launcher),'--help'],env={**os.environ,'LIGHTNING_TRAIN_PYTHON':str(fake)},check=True)
    args=json.loads(log.read_text())
    assert args[:2]==['-u','scripts/train_local.py']
    # Help bypasses the GPU probe; the actual launch remains explicitly CUDA-only.
    assert args[-2:]==['--device','cuda']
    assert args[args.index('--models')+1]=='stage1'
    assert args[args.index('--prefix')+1]=='lit'


def test_lightning_results_include_partial_checkpoints_without_data(tmp_path):
    exporter=copy_script(tmp_path,'download_lightning_results.sh')
    files={'runs/lit6h-stage1-main/last.pt':'checkpoint',
           'runs/lit6h-stage1-main/run.json':'{}',
           'artifacts/training_logs/lit6h_local.log':'progress',
           'artifacts/lit6h-stage1_cache/train/latent.npy':'large cache',
           'archieve/gbq_credentials.json':'never upload',
           'runs/mac6h-stage1-main/last.pt':'other experiment'}
    for name,content in files.items():
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content)
    subprocess.run(['bash',str(exporter),'lit6h'],check=True,capture_output=True,text=True)
    with tarfile.open(tmp_path/'artifacts/lit6h_results.tar.gz') as archive:
        names=set(archive.getnames())
    assert 'runs/lit6h-stage1-main/last.pt' in names
    assert 'artifacts/training_logs/lit6h_local.log' in names
    assert not any('cache' in x or 'credentials' in x or 'mac6h' in x for x in names)
