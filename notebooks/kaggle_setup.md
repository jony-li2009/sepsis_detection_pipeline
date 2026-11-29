# Kaggle training

Use the refreshed `artifacts/sepsis_gpu_bundle_known_onset.tar.gz`, its `.sha256` file, and `notebooks/kaggle_sepsis_run.ipynb`. The data are identical to the current Lightning/Mac inputs. There are no new BigQuery queries or credentials to upload.

1. Create a **private Kaggle dataset**, named for example `sepsis-training-6h`, and upload the bundle and checksum. Kaggle may expand the archive; the notebook supports both formats. Confirm the dataset remains private. [Dataset upload and privacy](https://www.kaggle.com/docs/datasets).
2. Create a private notebook and choose **File → Import Notebook** to import `kaggle_sepsis_run.ipynb`. Attach your dataset through **Add Input**. [Notebook import](https://www.kaggle.com/general/183512).
3. Enable **Internet** for package installation and **GPU T4 x2** under Session options. The updated notebook defaults to DDP on both T4s, with global batch 512 and two workers per GPU; set USE_DDP=False for the original single-GPU run. Set `BUNDLE_INPUT` in the first cell to the exact attached input folder shown by Kaggle.
4. Keep `MODE="check"` for the first execution. This installs an isolated CUDA environment (and a separate Python 3.12 when Kaggle’s notebook Python is unsupported) and checks all four model paths on a small real-data batch. It does not fit a scientific model. Actual CUDA compatibility must be checked in your Kaggle session.
5. After the check passes, use `MODE="train"`, `LOOKBACK_HOURS=6`, `MODELS=["stage1"]`, and `SESSION_HOURS=10`. DDP uses a separate `kgddp6h` prefix. Start a saved training version using **Save Version → Save & Run All**. This starts a fresh execution, including installation; it does not continue an already running interactive process. Stop an interactive GPU session first if it is still running and you intend to use the saved run instead.

## Output and continuation

The workspace uses scratch storage `/kaggle/temp/sepsis_project` for code, environments and extracted inputs. When Kaggle provides expanded immutable inputs, the data stay on that input mount. All runs, epoch checkpoints, logs, resolved configurations and frozen caches go to **`/kaggle/working/sepsis_outputs`**. The Python environment and duplicate dataset are not included in saved outputs.

Kaggle documents 12-hour GPU sessions and up to 20 GB of saved output. Your account currently reports a 30-hour weekly quota; check its remaining balance before each run. [Notebook limits and outputs](https://www.kaggle.com/docs/notebooks), [GPU quota](https://www.kaggle.com/docs/efficient-gpu-usage).

The launcher keeps the scientific epoch limit at 30 and checks a session budget between completed epochs. It uses the preceding epoch's measured duration to decide whether another epoch fits. A paused run retains its full epoch checkpoints and `last.pt`, but **does not finalize model selection or thresholds**. Early stopping still uses balanced validation BCE. Session budgets are runtime settings and can change between sessions without changing the model configuration.

The first epoch's duration is not yet known; an epoch can exceed the budget. Setup, restoration, finalization and Stage 2 caching also take time. The 10-hour default leaves margin, but is not a guarantee against Kaggle's session termination. Monitor the first epoch and save/download progress as needed. A hard interruption repeats the unfinished epoch.

After a saved run completes, confirm its checkpoints appear in the version's **Output** tab. For a continuation, create another private notebook from the same template, attach the same data bundle and the **previous saved notebook's outputs** through Add Input, and set `RESUME_INPUT` to that output input folder. The helper copies the previous `runs/` and `artifacts/` into the writable output directory before training. Leave the batch size, model settings, prefix and total epoch limit unchanged. It refuses to overwrite existing progress in the same session.

For interactive execution, download the checkpoints before stopping the session. Merely placing files in `/kaggle/working` does not remove the need to save a notebook output version or download them. Keep notebook/output versions and datasets private; their sharing settings are independent.

When Stage 1 has both `selection.json` and `thresholds.json`, use the same restored output with `MODELS=["stage2"]`. Then train baselines with `MODELS=["lstm","single_tft"]`. Cache creation resumes from completed checksum-verified splits. Each epoch is retained, `best.pt` uses minimum balanced validation BCE, and `last.pt` supports resume. The default is one configuration per model; the full ten-configuration search is a separate experiment and is not launched by this notebook.

Run three-hour history later using the matching three-hour bundle and `LOOKBACK_HOURS=3`. DDP uses `kgddp3h` / `kgddp6h`; the original single-GPU runner uses `kg3h` / `kg6h`. Patient partitions, features, outcomes and cutoff rules remain unchanged. Select histories/models on validation before final test evaluation; do not use the reserved cohort for fitting or selection.

The setup supports notebook kernels outside Python 3.11/3.12 by downloading a separate Python 3.12 through uv into scratch storage. The notebook kernel remains unchanged; training runs in `.venv-kaggle`. [Managed Python installation](https://docs.astral.sh/uv/guides/install-python/).

For DDP setup, small updates to an existing upload, batch sizing and launch commands, see [kaggle_ddp_setup.md](kaggle_ddp_setup.md). Keep batch size and worker settings fixed on resume; changing the batch requires a separate experiment.

For the user’s fixed 30-epoch plan, the updated DDP notebook sets `EARLY_STOPPING=False` and passes `--no-early-stop`. The session budget remains active, and `best.pt` remains selected by validation loss. Keep the original total epoch limit when resuming.
