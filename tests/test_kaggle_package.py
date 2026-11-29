import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
import pytest
import torch


def helper():
    spec=importlib.util.spec_from_file_location('kaggle_workspace','scripts/kaggle_workspace.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def expanded_bundle(path):
    for name in ['pyproject.toml','scripts/train_local.py','data/processed/example/x.npy']:
        target=path/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text('test')


@pytest.mark.parametrize('archive_name',[None,'sepsis_gpu_bundle_known_onset.tar.gz',
                                       'sepsis_gpu_bundle_v9_minimum_vitals.tar.gz'])
def test_kaggle_stages_readonly_inputs_and_saved_outputs(tmp_path,archive_name):
    source=tmp_path/'input';source.mkdir();root=source/'expanded'
    expanded_bundle(root)
    if archive_name:
        archive=source/archive_name
        with tarfile.open(archive,'w:gz') as bundle:
            for item in root.iterdir():bundle.add(item,arcname=item.name)
        Path(str(archive)+'.sha256').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name)
        __import__('shutil').rmtree(root)
    project=tmp_path/'scratch/project';outputs=tmp_path/'working/sepsis_outputs'
    helper().stage(source,project,outputs)
    (project/'runs/checkpoint.pt').write_text('weights')
    assert (outputs/'runs/checkpoint.pt').read_text()=='weights'
    assert (project/'data/processed/example/x.npy').read_text()=='test'
    assert project.joinpath('data').is_symlink()==(archive_name is None)
    assert not (outputs/'data').exists()


def test_kaggle_restores_saved_checkpoints_without_overwriting_progress(tmp_path):
    source=tmp_path/'input';expanded_bundle(source)
    previous=tmp_path/'prior/sepsis_outputs'
    (previous/'runs/run1').mkdir(parents=True)
    (previous/'runs/run1/last.pt').write_text('completed epoch')
    outputs=tmp_path/'output'
    helper().stage(source,tmp_path/'project',outputs,tmp_path/'prior')
    assert (outputs/'runs/run1/last.pt').read_text()=='completed epoch'
    with pytest.raises(ValueError,match='refusing to overwrite'):
        helper().stage(source,tmp_path/'other_project',outputs,tmp_path/'prior')
    assert not (tmp_path/'other_project').exists()


def test_budget_pauses_without_finalizing_and_resumes_same_run(tmp_path,monkeypatch):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    import sepsis_rerun.train as runner
    torch.set_num_threads(2)
    c=config(tmp_path);c['training']['epochs']=2
    synthetic_raw(c);prepare(c);pack(c)
    clock=[0.];original_score=runner.validation_score
    monkeypatch.setattr(runner.time,'perf_counter',lambda:clock[0])
    def score(*args,**kwargs):
        value=original_score(*args,**kwargs);clock[0]+=10.;return value
    monkeypatch.setattr(runner,'validation_score',score)
    run=runner.train(c,'lstm','budget',time_limit_seconds=15)
    assert (run/'epoch_001.pt').exists() and not (run/'epoch_002.pt').exists()
    assert not (run/'selection.json').exists() and not (run/'thresholds.json').exists()
    assert json.loads((run/'session_progress.json').read_text())['status']=='partial'
    runner.train(c,'lstm','budget',resume=True)
    assert (run/'epoch_002.pt').exists() and (run/'thresholds.json').exists()
    assert json.loads((run/'session_progress.json').read_text())['status']=='complete'


def test_zero_session_budget_does_not_start_an_epoch(tmp_path):
    from test_pipeline import config,synthetic_raw
    from sepsis_rerun.prepare import prepare
    from sepsis_rerun.arrays import pack
    from sepsis_rerun.train import train
    c=config(tmp_path);synthetic_raw(c);prepare(c);pack(c)
    run=train(c,'lstm','zero-budget',time_limit_seconds=0)
    assert not list(run.glob('*.pt'))
    assert json.loads((run/'session_progress.json').read_text())['completed_epochs']==0


@pytest.mark.parametrize('filename',['kaggle_sepsis_rerun.ipynb','kaggle_v9_minimum_vitals.ipynb',
                                     'kaggle_v9_per_stay_head.ipynb'])
def test_kaggle_notebook_code_cells_compile(filename):
    notebook=json.loads((Path('notebooks')/filename).read_text())
    assert notebook['nbformat']==4
    for i,cell in enumerate(notebook['cells']):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell{i}','exec')


def test_v9_bundle_verification_detects_changed_data_and_wrong_identity(tmp_path):
    spec=importlib.util.spec_from_file_location('verify_v9_bundle','scripts/verify_v9_bundle.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=tmp_path/'data/source';source.mkdir(parents=True)
    (source/'manifest.json').write_text(json.dumps({'dataset_id':'expected-source'}))
    feature=source/'x.npy';feature.write_bytes(b'measured features')
    manifest={'rolling_feature_root':'data/source','source_dataset_id':'expected-source',
              'files':{'data/source/x.npy':hashlib.sha256(feature.read_bytes()).hexdigest()}}
    marker=tmp_path/'sepsis_v9_bundle_manifest.json';marker.write_text(json.dumps(manifest))
    module.verify(tmp_path)
    feature.write_bytes(b'changed features')
    with pytest.raises(ValueError,match='checksum mismatch'):module.verify(tmp_path)
    feature.write_bytes(b'measured features')
    (source/'manifest.json').write_text(json.dumps({'dataset_id':'wrong-source'}))
    with pytest.raises(ValueError,match='Wrong source dataset'):module.verify(tmp_path)


@pytest.mark.parametrize('supported',[False,True])
def test_kaggle_setup_bootstraps_only_for_unsupported_host_python(tmp_path,supported):
    import os
    import shutil
    import subprocess
    import sys
    project=tmp_path/'project';(project/'scripts').mkdir(parents=True)
    shutil.copyfile('scripts/setup_kaggle.sh',project/'scripts/setup_kaggle.sh')
    driver=project/'mock_python'
    driver.write_text('#!'+sys.executable+'\n'+"import json,os,sys\nfrom pathlib import Path\nargs=sys.argv[1:]\nwith open('calls.jsonl','a') as f:f.write(json.dumps(args)+chr(10))\nif '-c' in args and 'sys.exit(' in args[1]:sys.exit(0 if os.environ['MOCK_SUPPORTED']=='1' else 1)\nif 'venv' in args:\n p=Path('.venv-kaggle/bin/python');p.parent.mkdir(parents=True,exist_ok=True)\n p.write_bytes(Path(__file__).read_bytes());p.chmod(0o755)\n")
    driver.chmod(0o755)
    subprocess.run(['bash','scripts/setup_kaggle.sh'],cwd=project,
                   env={**os.environ,'KAGGLE_SETUP_PYTHON':str(driver),'MOCK_SUPPORTED':str(int(supported))},check=True)
    calls=[json.loads(line) for line in (project/'calls.jsonl').read_text().splitlines()]
    uv_calls=[args for args in calls if args[:2]==['-m','uv']]
    assert bool(uv_calls)==(not supported)
    if not supported:assert uv_calls[0]==['-m','uv','venv','--python','3.12','--seed','.venv-kaggle']
    assert ['-m','pip','check'] in calls
