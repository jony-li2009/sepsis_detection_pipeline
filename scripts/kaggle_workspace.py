"""Stage immutable Kaggle inputs on scratch disk and outputs in /kaggle/working."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


def stage(input_path,project,outputs,resume_input=None):
    source=Path(input_path).resolve();project=Path(project).resolve();outputs=Path(outputs).resolve()
    if not source.is_dir():raise ValueError('Select the attached bundle folder under /kaggle/input')
    roots=[p.parent for p in source.rglob('pyproject.toml') if (p.parent/'scripts/train_local.py').exists()]
    if len(roots)>1:raise ValueError('Multiple expanded bundles found; select one input folder')
    if project.exists():raise ValueError('Scratch project exists; reuse it or choose a fresh path')
    previous_root=None
    if resume_input:
        previous=Path(resume_input).resolve()
        candidates=[previous] if (previous/'runs').exists() else [p for p in previous.rglob('sepsis_outputs') if (p/'runs').exists()]
        if len(candidates)!=1:raise ValueError('Select one prior saved notebook output containing sepsis_outputs/runs')
        if outputs.exists() and any(outputs.iterdir()):raise ValueError('Output directory is not empty; refusing to overwrite current progress')
        previous_root=candidates[0]
    project.mkdir(parents=True)
    if roots:
        root=roots[0]
        for item in root.iterdir():
            if item.name=='data':continue
            if item.is_dir():shutil.copytree(item,project/item.name)
            else:shutil.copy2(item,project/item.name)
        (project/'data').symlink_to(root/'data',target_is_directory=True)
        verified='Expanded input; Kaggle preserves the uploaded dataset version'
    else:
        archives=list(source.rglob('sepsis_gpu_bundle_*.tar.gz'))
        if len(archives)!=1:raise ValueError('Expected one current GPU bundle, expanded or compressed')
        archive=archives[0];checksum=Path(str(archive)+'.sha256')
        if not checksum.exists():raise ValueError('Attach the matching archive .sha256 file')
        digest=hashlib.sha256()
        with archive.open('rb') as reader:
            for chunk in iter(lambda:reader.read(1048576),b''):digest.update(chunk)
        expected=checksum.read_text().split()[0]
        if digest.hexdigest()!=expected:raise ValueError('Uploaded bundle checksum mismatch')
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                p=Path(member.name)
                if p.is_absolute() or '..' in p.parts or member.issym() or member.islnk():
                    raise ValueError('Unsafe bundle member: '+member.name)
            bundle.extractall(project,filter='data')
        verified='Compressed archive SHA256 verified: '+expected
    outputs.mkdir(parents=True,exist_ok=True)
    if previous_root:
        for name in ['runs','artifacts']:
            old=previous_root/name
            if old.exists():shutil.copytree(old,outputs/name)
    for name in ['runs','artifacts']:
        dest=outputs/name;dest.mkdir(exist_ok=True)
        target=project/name
        if target.exists():raise ValueError('Bundle unexpectedly contains model output: '+name)
        target.symlink_to(dest,target_is_directory=True)
    (outputs/'workspace.json').write_text(json.dumps({'input':str(source),'project':str(project),
          'outputs':str(outputs),'verification':verified,'restored_from':str(resume_input) if resume_input else None},indent=2)+'\n')
    print('Project:',project,'; outputs:',outputs,';',verified,flush=True)
    return project


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--project',default='/kaggle/temp/sepsis_project')
    parser.add_argument('--outputs',default='/kaggle/working/sepsis_outputs')
    parser.add_argument('--resume-input')
    args=parser.parse_args();stage(args.input,args.project,args.outputs,args.resume_input)
