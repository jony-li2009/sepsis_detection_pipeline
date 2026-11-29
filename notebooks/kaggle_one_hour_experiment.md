# One-hour forecast with six-hour history

**Historical rolling-positive protocol. Superseded for the current experiment by [the exact onset-anchored guide](kaggle_onset_anchored_experiment.md). Do not start this package for the newly agreed one-positive-per-stay design.**

This controlled experiment trains a newly initialized vital-only Stage 1 TFT with **one output**, for sepsis onset within the next hour. It uses the same full 12-bin history, 55 numeric vital features, categorical inputs, patient partitions, seed, global batch 1024, hidden size 64, dropout 0.1, Adam learning rate 0.001 and training-derived positive weight as the downloaded nine-horizon run. Class sampling and cohort eligibility are preserved. It does not initialize from that run's weights.

The pilot has a **10-epoch cap**, retains every epoch, and disables early stopping. A five-hour session budget can pause it between completed epochs; repeat the same command to resume. This cap is a compute budget, not a change to the learning-rate schedule (there is no scheduler). The saved best checkpoint still minimizes balanced validation BCE, now for one horizon. Plot one-hour AUPRC and AUROC as well as class-specific losses for all saved epochs. The original run is preserved.

## Attach the small code update

Upload `artifacts/sepsis_one_hour_code_update.tar.gz` and its matching `.sha256` as a private Kaggle dataset and attach it to the existing notebook. Keep the original data bundle attached. The update contains source code and this guide, without patient data, credentials or scientific checkpoints. Kaggle usually expands the archive.

After the existing workspace preparation cell, run:

```python
from pathlib import Path
import runpy
helpers = list(Path('/kaggle/input').rglob('apply_sepsis_one_hour_update.py'))
assert len(helpers) == 1, 'Attach one expanded one-hour code update dataset.'
runpy.run_path(str(helpers[0]))['apply_update'](
    helpers[0].parent, Path('/kaggle/temp/sepsis_project'))
```

The helper verifies the update's files before copying. The existing editable `.venv-kaggle` environment can use this code without reinstalling training dependencies. Apply updates after any existing trainer has stopped.

## Prepare and audit using CPU

Run this cell before enabling GPU:

```python
import subprocess
project = '/kaggle/temp/sepsis_project'
python = str(Path(project) / '.venv-kaggle/bin/python')
subprocess.run([python, 'scripts/prepare_horizon_experiment.py',
                '--lookback', '6', '--horizons', '1'], cwd=project, check=True)
```

The projection writes only the one-hour label/eligibility arrays, roughly 21 MB, into project scratch `work/horizon_datasets/`. It aliases the existing input features, history indices and patient metadata. Source observations and normalization are preserved, and neither test arrays nor GBQ are accessed. Audit output persists in `artifacts/horizon_audits/sepsis_rerun_v7_known_onset_charttime-forecast1h.json`. A clean workspace regenerates this small projection before resuming the same run.

Expected counts: 3,436,764 eligible training windows, 9,487 positive targets, 3,427,277 negative targets, and positive weight 361.260356. Validation has 727,253 eligible windows with 1,855 positive targets and 725,398 negative targets. Training weights come from training only. Full history means 12 time bins; internal missing measurements remain represented by masks. Median history has measurements in six bins, with no entirely unobserved histories.

## Train using both T4 GPUs

Enable GPU T4 x2 and run the check:

```python
subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--lookback', '6',
                '--horizons', '1', '--models', 'stage1',
                '--batch-size', '1024', '--workers', '2', '--check'],
               cwd=project, check=True)
```

Then start the pilot:

```python
subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--lookback', '6',
                '--horizons', '1', '--models', 'stage1',
                '--batch-size', '1024', '--workers', '2',
                '--epochs', '10', '--session-hours', '5', '--no-early-stop'],
               cwd=project, check=True)
```

The forecast suffix is added automatically. Run output is `/kaggle/working/sepsis_outputs/runs/kgddp6h-forecast1h-stage1-main/`; console log is `/kaggle/working/sepsis_outputs/artifacts/training_logs/kgddp6h-forecast1h_ddp.log`. `epoch_001.pt`, etc. are saved along with `last.pt` and the best-so-far `best.pt`. Selection/threshold files are finalized after the pilot completes, not at a budget pause. All epoch checkpoints can be reviewed even during a pause. Resume with the exact same settings, restoring previous outputs through the existing notebook workflow after a session restart.

One output removes eight output columns; the shared TFT backbone remains. Do not assume a ninefold speedup. The previous run took about 31 minutes per epoch; measure the new run's actual duration. Save/download the run before manually stopping the GPU session. Trainer exit does not turn off the Kaggle accelerator.

```python
import shutil
shutil.make_archive('/kaggle/working/kgddp6h-forecast1h-stage1-main', 'zip',
                   root_dir='/kaggle/working/sepsis_outputs/runs',
                   base_dir='kgddp6h-forecast1h-stage1-main')
```

## Local alternative and checkpoint review

The local launcher supports the same parameter:

```bash
.venv-train/bin/python scripts/train_local.py --lookback 6 --horizons 1 \
  --models stage1 --device mps --batch-size 1024 --prefix mac1hour
```

The default local launcher retains its existing stopping policy; the fixed 10-epoch, no-early-stop pilot above uses the DDP launcher. Using MPS changes the training backend and single-process behavior, so it is a separate experiment. Local code checks do not start scientific training.

After extracting the Kaggle pilot ZIP into local `runs`, prepare the local projection and review:

```bash
.venv-train/bin/python scripts/prepare_horizon_experiment.py --horizons 1
.venv-train/bin/python scripts/evaluate_validation.py \
  --run-dir runs/kgddp6h-forecast1h-stage1-main --device mps --batch-size 1024 \
  --output artifacts/kaggle_one_hour_validation
```

Omitting `--epochs` evaluates all saved epochs. The existing review module supports a single forecast head. Test-set evaluation remains deferred.

## Interpretation

Compare with the original model's **one-hour** forecast: epoch 3 window AUPRC 0.037402, AUROC 0.833574 and balanced BCE 0.507538. Among the four reviewed original epochs, epoch 9 has higher one-hour AUPRC (0.046264) but worse AUROC (0.808486) and BCE (0.713999). These are not six-hour forecast metrics. The one-hour validation target prevalence is 0.2551%; keep this population unchanged.

A clear improvement supports investigating interactions between shared forecast tasks. Multi-task gradient interference is a known possibility, but it has not been demonstrated in this model. [Primary research: Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782).

Weak one-hour results would leave several explanations open: data extraction/label problems, sparse vital inputs, optimization, model capacity or limited available signal. This ablation alone cannot distinguish them. Three epochs of the previous run already contained 10,071 Adam updates and about 10.3 million overlapping window presentations; an epoch number alone does not establish whether overfitting is unusually early.
