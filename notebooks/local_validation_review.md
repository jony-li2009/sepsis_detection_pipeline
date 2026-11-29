# Review the downloaded Kaggle Stage 1 checkpoints

The exported Kaggle run completed nine epochs. Early stopping selected epoch 3, with balanced validation BCE 0.5463466553. The original run and its checkpoints are preserved in `runs/kgddp6h-stage1-main`; `selection.json` uses zero-based epoch numbering (`best_epoch: 2`). This review does not resume training.

In Kaggle, after training stops, archive the entire run folder in a new notebook cell:

```python
import shutil
shutil.make_archive(
    '/kaggle/working/kgddp6h-stage1-main', 'zip',
    root_dir='/kaggle/working/sepsis_outputs/runs',
    base_dir='kgddp6h-stage1-main',
)
```

Download `/kaggle/working/kgddp6h-stage1-main.zip` from Output and confirm it is present on your Mac before shutting down the GPU session. Keep the original ZIP as the immutable export. The run folder includes epoch checkpoints, `best.pt`, `last.pt`, `run.json`, configuration, epoch log and any completed selection/threshold files. For the full console log, also download `/kaggle/working/sepsis_outputs/artifacts/training_logs/kgddp6h_ddp.log`. Do not use Save & Run All merely to save this interactive run; it launches a new training execution.

On your Mac, extract the ZIP into the project's `runs` directory. The resulting path should be `runs/kgddp6h-stage1-main/epoch_003.pt`. Do not replace the separate `mac6h-stage1-main` run.

Use the existing `.venv-train` environment. From `/Users/fayinli/Documents/personal/sepsis_detection`, start with epochs 1, 3, 6 and 9:

```bash
.venv-train/bin/python scripts/evaluate_validation.py \
  --run-dir runs/kgddp6h-stage1-main \
  --epochs 1 3 6 9 --device mps --batch-size 1024
```

The Mac inference probe found batch 1024 faster than 256. `--device auto` uses Apple MPS when available or CPU; `--device cpu` is also supported. Completed inference caches require the same device and batch size when reused; choose a different `--output` directory when changing these settings. The checkpoint configuration is copied for inference, with backend and inference batch overridden; saved training configuration and weights are not modified. The data identity and patient split must match the existing local processed dataset. No GPU/cloud connection, GBQ query or training-data regeneration is needed. Do not interrupt an unrelated local trainer; run evaluation when its resources are available.

For all saved epochs, omit `--epochs`. To calculate directly comparable end-of-epoch **training** and validation balanced BCE, add `--include-train`; it processes the full training split and takes substantially longer. All checkpoint review accesses validation (and optionally train) only; it does not read test arrays or select on test outcomes.

Outputs under `artifacts/kaggle_stage1_validation`:

- `epoch_summary.csv`: recalculated balanced validation BCE, original checkpoint BCE and numerical difference; comparable train BCE when requested.
- `per_horizon_metrics.csv`: positive/negative BCE, ordinary and weighted BCE, balanced BCE, AUPRC, AUROC, stay-balanced ranking metrics and prevalence, Brier score, ECE, precision and sensitivity at validation-fitted thresholds. Window and stay-balanced AUPRC have different prevalence baselines.
- `reliability_bins.csv`: observed event rate versus mean raw model score in ten fixed bins for each horizon and checkpoint.
- Checkpoint-specific `logits.npy` and checksum manifests allow completed inference passes to be reused. Interrupted passes restart without trusting incomplete output.
- `review.json`: dataset/split identity and validation-only scope.

To reproduce the figures after evaluation completes, install `matplotlib` in the same environment and run:

```bash
.venv-train/bin/python scripts/plot_validation_review.py
```

This reads the completed review CSV files and original epoch log, then writes `checkpoint_diagnostics.png` and `.pdf` into the review directory. It does not run inference or read dataset arrays.

BCE is calculated from raw logits so saturated probabilities cannot hide confident mistakes. Raw weighted-loss model scores are not assumed calibrated under natural event prevalence; Brier/ECE and reliability bins are diagnostics. Operating-point thresholds are fitted and measured on the same validation set, so their performance is a validation diagnostic, not an independent test estimate. These are point estimates for checkpoint review; uncertainty intervals and the final test evaluation come after model/lookback/selection choices are locked.

The ZIP CRC and all 18 extracted files were verified against the original export. Checkpoint dataset/split identities match the local data. The script has passed three synthetic checkpoint/inference/cache tests, including agreement with recorded balanced validation BCE, saturated-logit handling and a guard against test-set reads. Actual full-validation review of epochs 1, 3, 6 and 9 is complete, with BCE reproduced within 3e-8. Results are saved separately under `artifacts/kaggle_stage1_validation`; interpretation is in `report/kaggle_stage1_validation_review.md`. The test set remains untouched.
