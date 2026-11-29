"""Regenerate the portable GPU notebook without requiring notebook tooling."""
import json
from pathlib import Path


def markdown(text):return {'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}
def code(text):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':text.splitlines(keepends=True)}

cells=[markdown('''# Sepsis rerun on a remote GPU
Use a private CUDA GPU runtime (Python 3.11/3.12). Prepare and bundle data locally first. Transfer the bundle to persistent storage you control; do not upload the BigQuery credential. All results below are newly computed. Full experiments and 1,000 patient bootstraps are required for publication.'''),
code('''from pathlib import Path
import os
# Set this to the location of your transferred bundle (e.g., mounted private Drive).
bundle_path = Path('/content/sepsis_gpu_bundle_known_onset.tar.gz')
workdir = Path('/content/sepsis_rerun')
workdir.mkdir(parents=True, exist_ok=True)
import tarfile
with tarfile.open(bundle_path) as archive:
    archive.extractall(workdir, filter='data')
os.chdir(workdir)
'''),
code("%pip install -e '.[train]'\n"),
code('''import torch
assert torch.cuda.is_available(), 'Select a GPU runtime before training.'
print(torch.cuda.get_device_name())
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
'''),
markdown('''## One-configuration check
These commands are useful for checking setup. Use the full search below for the publication rerun. Checkpoints and logs are saved under runs/. Use --resume with the same run ID if a job is interrupted.'''),
code('!sepsis-rerun train --model stage1 --run-id onset-stage1-main\n'),
code('!sepsis-rerun cache --checkpoint runs/onset-stage1-main/best.pt --output artifacts/onset_stage1_cache_main\n'),
code('!sepsis-rerun train --model stage2 --run-id onset-stage2-main --cache artifacts/onset_stage1_cache_main\n'),
code('!sepsis-rerun train --model lstm --run-id onset-lstm-main\n!sepsis-rerun train --model single_tft --run-id onset-single-tft-main\n'),
markdown('''## Full validation-only searches
Run this section instead of the one-configuration section. It searches ten configurations for each model, freezes Stage 1 and stops before test evaluation. Compare histories on validation, then lock the chosen history and run the final evaluation cell. This can take hours. Use persistent compute/storage.'''),
code('!bash scripts/run_lookbacks_sequential.sh 6h-only\n'),
markdown('''## Three-hour comparison
Unpack `sepsis_gpu_bundle_known_onset_lookback6bins.tar.gz` into the same workdir after completing six-hour training. Then run the next cell. The README describes comparison on common validation timestamps. Both histories share patient partitions. Test data must not select the lookback. To run both in order automatically, unpack both bundles and replace the preceding command with `bash scripts/run_lookbacks_sequential.sh both`. Keep runs, caches and logs on persistent storage.'''),
code('!bash scripts/run_gpu.sh configs/lookback_6bins.yaml onset3h validation-only\n'),
markdown('''## Final evaluation after locking the lookback
The cell below evaluates the six-hour configuration. Substitute the selected config and its run prefix if validation selects another history. Completed searches are reused.'''),
code('!bash scripts/run_gpu.sh configs/rerun.yaml onset6h final\n'),
markdown('''## Save results before ending the GPU session
Download the resulting archive to your local project and extract it there. It contains checkpoints, thresholds, logs, cached frozen latents and the generated report. Run `sepsis-rerun report` locally afterward to combine data audits and remote model results.'''),
code('''import tarfile
result_path = Path('/content/sepsis_rerun_results.tar.gz')
with tarfile.open(result_path, 'w:gz') as archive:
    for folder in ['runs', 'artifacts', 'report']:
        if Path(folder).exists(): archive.add(folder, arcname=folder)
print(result_path)
# In Colab: from google.colab import files; files.download(str(result_path))
''')]
notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}},'nbformat':4,'nbformat_minor':5}
Path('notebooks/remote_gpu_rerun.ipynb').write_text(json.dumps(notebook,indent=2)+'\n')
