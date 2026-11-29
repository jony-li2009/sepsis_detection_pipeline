# Exact onset-anchored positives: one-hour pilot

This replaces the previously prepared rolling-positive pilot. For a forecast horizon h, each eligible positive stay supplies exactly one prediction at onset minus h hours, with a full six-hour, 12-bin input history. Positive stays supply no other samples for that head, including no negative samples. Negative stays retain all eligible rolling windows, with full future follow-up before ICU discharge for each horizon. Weights are recomputed from the resulting training samples only.

Positive histories were rebuilt from timestamped measurements using exact endpoint-relative bin boundaries. Most onsets do not align with the original admission-relative bins. No rounding to the nearest future grid point is used. Missing bins, counts, deltas, clipping, bedside charttime availability, and laboratory storetime/24-hour expiry are retained. Normalization is inherited from the original training-only statistics to keep this transformation controlled. Patient partitions, label phenotype and reserved-stay exclusion are unchanged.

The new input is a compact positive-feature cache; existing negative histories remain in the original attached dataset. CPU preparation creates small metadata/target arrays and aliases the original histories. It never contacts BigQuery and never reads test arrays. The local BigQuery extraction has already been completed. The current anchored runner supports Stage 1 scientific training; Stage 2 sampling will need a separate explicit protocol rather than inheriting this benchmark automatically.

## Upload and install

Upload `artifacts/sepsis_onset_anchored_update.tar.gz` and its `.sha256` file as a **private Kaggle dataset**, and attach it alongside the original GPU data bundle. Use this update instead of the previous `sepsis_one_hour_code_update.tar.gz`. The new update contains MIMIC-derived positive features, source code and the guide, with no credentials or checkpoints.

After preparing `/kaggle/temp/sepsis_project` through your existing notebook, run:

```python
from pathlib import Path
import runpy
helpers = list(Path('/kaggle/input').rglob('apply_sepsis_anchor_update.py'))
assert len(helpers) == 1, 'Attach one expanded exact-anchor update.'
project = '/kaggle/temp/sepsis_project'
runpy.run_path(str(helpers[0]))['apply_update'](helpers[0].parent, Path(project))
```

This verifies every update file before copying. Existing `.venv-kaggle` dependencies are sufficient. Install after any previous trainer has stopped.

The helper places the new positive cache in `work/anchored_inputs/` on scratch. This works when your existing `data/` folder is a symlink to Kaggle's read-only input; the attached data is not modified.

## Prepare using CPU

```python
import subprocess
python = str(Path(project) / '.venv-kaggle/bin/python')
subprocess.run([python, 'scripts/prepare_horizon_experiment.py',
                '--lookback', '6', '--sampling', 'onset_anchored',
                '--horizons', '1'], cwd=project, check=True)
```

The audit prints positive/negative counts, training positive weight, observed-history counts and exact endpoint checks. Each head must have positive-target count equal to the number of contributing positive stays. The positive count declines for longer horizons because history must be available before onset minus the horizon. Counts are documented in `report/onset_anchored_experiment_preparation.json` locally; the completed GPU data audit persists under `artifacts/horizon_audits/`.

Expected one-hour counts: **4,120 positive / 3,263,963 negative training windows**, with training positive weight **792.224029**; **819 positive / 691,924 negative validation windows**. These are 3,268,083 eligible training and 692,743 eligible validation rows. There are 3,829 contributing positive training patients and 789 positive validation patients. The six-hour head has 2,340 training / 454 validation positives, and twelve hours has 1,461 / 292. These counts already exclude histories without any observed vital measurement.

Scratch projections regenerate after a clean session; they should not be exported as standalone datasets because their negative-history links point to the original attached input. Preserve the update dataset and original input dataset version when resuming.

## Check and train with both T4 GPUs

Enable T4 x2 and verify:

```python
subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--lookback', '6',
                '--sampling', 'onset_anchored', '--horizons', '1',
                '--models', 'stage1', '--batch-size', '1024', '--workers', '2',
                '--check'], cwd=project, check=True)
```

Then start a new run:

```python
subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--lookback', '6',
                '--sampling', 'onset_anchored', '--horizons', '1',
                '--models', 'stage1', '--batch-size', '1024', '--workers', '2',
                '--epochs', '10', '--session-hours', '5', '--no-early-stop'],
               cwd=project, check=True)
```

This keeps hidden size 64, continuous hidden size 32, four attention heads, dropout 0.1, Adam learning rate 0.001, seed 20261003 and the full six-hour history. It initializes new weights, saves every epoch and selects by one-hour balanced validation BCE. The pilot is ten epochs with early stopping disabled; the five-hour budget pauses safely between completed epochs. Repeat the same settings to resume. Keeping all negative windows means this remains a large window dataset; measure its actual epoch duration.

The epoch log and automatic `best.pt` use the anchored validation view as a training diagnostic. Final deployment checkpoint review and testing must use rolling forecasts, as clarified by the user. All saved epochs remain available so final selection can be made from rolling validation before the test is opened.

Run output is `/kaggle/working/sepsis_outputs/runs/kgddp6h-anchored-forecast1h-stage1-main/`. It cannot resume into or overwrite the old rolling run because both the run name and dataset identity differ. The log is under `artifacts/training_logs/kgddp6h-anchored-forecast1h_ddp.log` within the same outputs folder.

Download after training:

```python
import shutil
shutil.make_archive('/kaggle/working/kgddp6h-anchored-forecast1h-stage1-main', 'zip',
                   root_dir='/kaggle/working/sepsis_outputs/runs',
                   base_dir='kgddp6h-anchored-forecast1h-stage1-main')
```

Download checkpoints and logs before manually stopping the GPU session. Trainer completion does not disable the Kaggle accelerator.

## Local check and later review

```bash
.venv-train/bin/python scripts/train_local.py --lookback 6 \
  --sampling onset_anchored --horizons 1 --models stage1 --device cpu \
  --batch-size 1024 --check
```

After extracting a completed cloud run into local `runs/`, review all saved epochs:

```bash
.venv-train/bin/python scripts/prepare_horizon_experiment.py \
  --sampling onset_anchored --horizons 1
.venv-train/bin/python scripts/evaluate_validation.py \
  --run-dir runs/kgddp6h-anchored-forecast1h-stage1-main \
  --device mps --batch-size 1024 --output artifacts/kaggle_anchored_one_hour_validation
```

For the later six-hour experiment, change `--horizons 1` to `--horizons 6`; the run and data projection receive a distinct suffix. Test-set evaluation is deferred and test features are not included in this update.

## Required rolling validation and final test

The model receives only current/past features. At each eligible 30-minute point, labels are scored retrospectively as sepsis within the next h hours. All eligible pre-onset positive-stay windows are evaluated, including earlier negative windows and multiple positive windows for a horizon. The future onset is never supplied to the model. The original rolling input bundle contains these trajectories.

Review each candidate epoch on the full rolling validation stream, for example locally:

```bash
.venv-train/bin/python scripts/evaluate_rolling.py \
  --checkpoint runs/kgddp6h-anchored-forecast1h-stage1-main/epoch_003.pt \
  --output artifacts/kaggle_anchored_one_hour_rolling/epoch_003 \
  --device mps --batch-size 1024
```

Repeat for other saved epochs with distinct output directories. This bridge verifies the checkpoint's pinned original source, normalization, patient split and feature schema; it does not bypass data-identity checks. Output includes rolling AUROC/AP, class losses, precision at the validation operating point, reliability bins, clinical event sensitivity, warning time, false-alert episodes and cross-horizon score ordering when multiple heads exist. Current scores are uncalibrated; no calibration or monotonic output constraint is silently applied. Point estimates are diagnostics; final patient-bootstrap uncertainty remains a reporting step.

After choosing one checkpoint and finishing model decisions, explicitly repeat its validation command with `--lock-selection`. This writes `locked_selection.json`. Only then can the same checkpoint be evaluated with `--split test --locked-validation PATH_TO_LOCKED_SELECTION`, using a distinct output directory. Test thresholds are copied from rolling validation, never refitted on test. The current one-hour pilot should not open test while the six-hour/model comparison remains undecided. The six-hour-history original bundle already contains full rolling test arrays; the small positive update does not contain or inspect them.

## Interpretation

The previous rolling validation AUROC 0.834/AUPRC 0.037 for one hour are **not directly comparable** with the anchored validation scores because the positive and negative populations have changed. To test whether joint forecast training harms performance, train the shared model on this same corrected sampling protocol and compare each corresponding head on identical horizon-specific validation samples. Comparing the old rolling run with this newly sampled one-hour run cannot isolate shared-backbone interference.

The anchored evaluation measures detection at the selected lead time. It does not by itself establish precision or false-alert burden throughout continuous clinical monitoring; that remains a separate evaluation.

A twelve-hour **within-horizon** classifier must also recognize onset one hour away. Training only at the twelve-hour boundary does not guarantee that behavior. Rolling evaluation checks the complete interval. Cross-horizon probability subtraction and statements about likely onset intervals require calibrated, coherent cumulative probabilities; independent weighted-BCE outputs and separately fitted thresholds do not establish them.
