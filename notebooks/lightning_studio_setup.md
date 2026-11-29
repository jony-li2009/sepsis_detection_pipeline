# Training the sepsis models in Lightning AI Studio

The prepared six-hour bundle is `artifacts/sepsis_gpu_bundle_known_onset.tar.gz` (about 492 MiB compressed; about 2.5 GiB of processed data after extraction). It contains the current inputs, labels, masks, normalization, patient partitions, code and audit reports. It excludes BigQuery credentials, raw exports, and the Mac's active model runs. Training requires no BigQuery connection. Keep the Studio private because the bundle contains MIMIC-derived patient data.

## 1. Prepare on CPU

Create a Studio in your own teamspace. Start on its free CPU machine. Upload the six-hour archive and its matching `.sha256` file by dragging them into the Studio VSCode file explorer. Lightning also offers Drive uploads; if using Drive, copy the uploaded file's path and use that path in the extraction command. [Studio setup](https://lightning.ai/docs/overview/ai-studio/), [upload instructions](https://lightning.ai/docs/overview/ai-studio/add-data).

Use persistent Studio storage. In the Studio terminal, assuming both uploaded files are in the Studio home:

```bash
cd /teamspace/studios/this_studio
sha256sum -c sepsis_gpu_bundle_known_onset.tar.gz.sha256
mkdir -p sepsis_run
tar -xzf sepsis_gpu_bundle_known_onset.tar.gz -C sepsis_run
cd sepsis_run
bash scripts/setup_lightning.sh
```

If the upload went to another folder, use its path for `cd` or the archive path. The installer requires Python 3.11/3.12 and creates `.venv-lightning` inside this project. If neither Python version is available, stay on CPU and run `conda install -y python=3.12`, then retry. Do not upload the Mac's `.venv-train` environment; Linux needs its own wheels.

The installer uses PyTorch 2.8.0 with CUDA 12.6 and pinned model/numerical packages. A locally installed CUDA toolkit is not required for these wheels. A sufficiently recent NVIDIA driver must be provided by the Studio. For a GPU needing the newer CUDA build, select it explicitly while setting up on CPU:

```bash
SEPSIS_CUDA_WHEEL=cu128 bash scripts/setup_lightning.sh
```

See [official PyTorch wheel installation](https://pytorch.org/get-started/previous-versions/). The Linux dependency installation and CUDA execution still need verification in your Studio; local checks do not prove remote GPU compatibility.

## 2. Check the credits and select one GPU

The pricing page's “up to 80 free GPU hours” is an estimate tied to **up to 30 introductory credits**, not a guaranteed separate 80-hour pool. It currently says registration gives 5 credits and adding a card gives 25 more. Your stated $5 balance should be used for initial planning unless your dashboard shows an additional allowance. Use the actual machine selector rate; prices and account eligibility can differ. Available hours are approximately `remaining credits / displayed credits per hour`, before other billable usage. [Pricing and offer terms](https://lightning.ai/pricing), [billing](https://api.lightning.ai/docs/platform/overview/faq/billing).

Select **one** NVIDIA GPU in the Studio machine selector. A T4 with 16 GB or L4 with 24 GB is a reasonable starting size for this configuration; choose among your available machines using their actual rates. This runner uses one GPU and does not distribute work across multiple GPUs. Set up packages and upload/extract data before switching to GPU so setup does not use the GPU budget. Allow disk space beyond the dataset for the CUDA environment, checkpoints and Stage 2 cache; 20 GB of free working space is a practical starting allowance, not a storage billing estimate.

Once the GPU is running:

```bash
cd /teamspace/studios/this_studio/sepsis_run
nvidia-smi
bash scripts/run_lightning.sh --check
```

The check runs all four model paths on a small real-data batch, including forward/backward passes, Adam updates, balanced validation scoring and frozen Stage 1 behavior. It saves `artifacts/lit6h_device_check.json`. This is a device check, not a fitted scientific model or runtime estimate. Stop here if it fails and preserve its error output.

## 3. Train six-hour Stage 1 first

```bash
bash scripts/run_lightning.sh
```

Defaults: six-hour history, Stage 1 TFT only, CUDA, batch size 256, four CPU threads, one fixed configuration, up to 30 epochs, and early stopping after six epochs without improvement in balanced validation BCE. Positive weighting is computed separately per forecast horizon from eligible training targets. All eligible training windows are used. The script does not touch test metrics or change the labels, features or partitions.

This creates:

- `runs/lit6h-stage1-main/best.pt` and `last.pt`.
- `runs/lit6h-stage1-main/epoch_001.pt`, `epoch_002.pt`, etc., for every completed epoch. These retain weights, optimizer/random states and the epoch's train/validation losses.
- `runs/lit6h-stage1-main/epochs.jsonl`, validation selection and threshold files.
- `artifacts/training_logs/lit6h_local.log`.
- `artifacts/local_configs/lit6h.yaml`.

Look at the epoch progress and the first complete epoch's duration before budgeting the remaining models. The training-step estimate excludes validation and caching. The Mac run has a separate prefix and remains an independent experiment; this package starts a new CUDA run.

`best.pt` uses minimum balanced validation BCE; other retained epochs allow comparison on validation with additional metrics without retraining. They do not change early stopping or authorize selecting by test results. Retaining 30 full checkpoints for all four models uses roughly 1 GB per history in addition to the other files. Results export includes these epoch checkpoints. Use the refreshed bundle/code before starting; an already running process needs a restart from its last completed epoch to pick up this change. Previously discarded epoch weights cannot be recovered.

Keep the training terminal available, or optionally use a `tmux` session if installed:

```bash
tmux new -s sepsis
bash scripts/run_lightning.sh
```

Detach with `Ctrl-B`, then `D`; reconnect with `tmux attach -t sepsis`. The runner already writes a persistent log. A Studio restart still terminates the process; `tmux` protects against terminal disconnection, not machine restarts.

Repeat the same training command after an interruption to resume from the last completed epoch. Work in the interrupted epoch is repeated. Do not change settings under the same prefix. For a smaller batch, start a separate configuration using `--batch-size 128 --prefix lit128`, then use that prefix consistently for subsequent stages. Changing `--epochs`, batch size or other training settings also needs a new prefix.

## 4. Continue with labs and the baselines

After Stage 1 completes, and if the budget permits:

```bash
bash scripts/run_lightning.sh --models stage2
bash scripts/run_lightning.sh --models lstm single_tft
```

Stage 2 builds frozen Stage 1 latents at each prediction bin, aligns the available lab snapshots, and fits the refinement model. Its cache is `artifacts/lit6h-stage1_cache/`. Cache creation may take substantial time even without optimization. An interrupted cache resumes from completed, checksum-verified splits. Cached test representations are created for later use, but no test metrics or test-based selection are performed.

To run all four models in sequence, reusing completed runs:

```bash
bash scripts/run_lightning.sh --models stage1 stage2 lstm single_tft
```

The full ten-configuration search per model is optional and much larger than the initial fit. Use a distinct prefix for it:

```bash
bash scripts/run_lightning.sh --prefix litsearch --trials 10 --models stage1 stage2 lstm single_tft
```

The one-configuration run is useful for the first experiment but does not fulfill the manuscript's full hyperparameter-search experiment.

## 5. Save results and stop the GPU

After training finishes or after stopping it with `Ctrl-C`:

```bash
bash scripts/download_lightning_results.sh lit6h
```

Download `artifacts/lit6h_results.tar.gz` from the Studio file browser. It contains this prefix's runs, completed-epoch checkpoints, logs, resolved configuration and setup environment records. The large latent cache stays in the Studio and can be regenerated from the selected Stage 1 checkpoint and current data. Keep the cache in persistent storage if you plan to resume Stage 2 promptly.

Then stop the Studio or switch it back to the free CPU machine. Finishing the Python process alone does not stop a billed GPU machine. Persistent files remain available when the Studio is stopped. Monitor actual account usage rather than relying on the advertising estimate. [Billing](https://api.lightning.ai/docs/platform/overview/faq/billing), [persistent Studio storage](https://lightning.ai/docs/overview/ai-studio/).

## 6. Three-hour comparison later

Upload `sepsis_gpu_bundle_known_onset_lookback6bins.tar.gz` and its `.sha256` file. On CPU, verify and extract it into the **same** project folder, preserving your `runs/`, environment and caches:

```bash
cd /teamspace/studios/this_studio
sha256sum -c sepsis_gpu_bundle_known_onset_lookback6bins.tar.gz.sha256
tar -xzf sepsis_gpu_bundle_known_onset_lookback6bins.tar.gz -C sepsis_run
cd sepsis_run
```

After switching back to GPU:

```bash
bash scripts/run_lightning.sh --lookback 3 --check
bash scripts/run_lightning.sh --lookback 3
bash scripts/run_lightning.sh --lookback 3 --models stage2 lstm single_tft
```

Three-hour artifacts use `lit3h`, with the same patient partitions and shared history-independent feature/label rules. Compare completed six- and three-hour workflows on common validation timestamps:

```bash
.venv-lightning/bin/python scripts/compare_lookbacks.py \
  --config configs/run.yaml --prefix lit6h \
  --config configs/lookback_6bins.yaml --prefix lit3h \
  --workflow
```

Select the lookback using validation before final test evaluation. Keep the reserved reconstruction-only cohort outside model selection and training.
