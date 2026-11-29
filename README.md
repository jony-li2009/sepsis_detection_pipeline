# Sepsis Run

Install with `python -m pip install -e '.[train]'`. The command is `sepsis-run`, the Python package is `sepsis_run`, and the default configuration is `configs/run.yaml`. After updating an existing checkout, repeat the install to register the renamed command. Existing dataset paths, experiment identifiers, and historical audit records retain their original names so saved data and checkpoints remain compatible. Existing GPU archives are snapshots of their original code; rebuild a bundle with `python scripts/package_v9_training.py` to include this rename.

> Current training data (2026-10-24): **official SQL reconstruction, six-hour histories with all seven vitals observed at least once, and non-overlapping lead-time specialist heads**. See [the protocol](report/lead_time_data_decision.md), [cohort audit](report/reconstructed_cohort_v8.md), [minimum-data comparison](report/minimum_vitals_impact.md), and [latest data pointer](report/latest_training_data.json). Data root: `work/lead_time_datasets/sepsis_rerun_v9_minimum_vitals_charttime-lead-time-no-overlap`.

The primary labels come from the verified official MIMIC SQL reconstruction over v3.1 components, with all culture specimens and baseline SOFA zero. The 8,396 formerly reserved stays are now positive candidates subject to the same filters. Existing patient assignments are preserved; normalization is refit using training histories and lab snapshots retained by the minimum-data rule. Earlier datasets, checkpoints and uploaded GPU packages retain their historical definitions and are not the current experiment. Publication metrics remain pending training and rolling evaluation.

The original `archieve/`, UCI clone and manuscript are preserved. The editor checklist is `report/sepsis_run_checklist.yaml`; subsequent user instructions supersede its variable-history and lab-arrival-only prediction rules.

For manuscript preparation, see the [publication table guide](report/publication_table_guide.md): it maps the current CSVs to main-paper and supplementary tables, records footnotes, and lists the remaining cohort flow diagram.

Training now samples **one eligible negative window per stay per head per epoch**, retaining positive-window weights and all-window validation. See [the sampling decision and counts](report/negative_sampling_decision.md). Use `--negative-sampling per_stay_head` and a fresh run prefix; stored windows remain the full candidate pool.

## Local workflow

Use Python 3.11/3.12. The installed environment is `.venv-train/`; no local GPU is needed for extraction, preparation, packing or CPU implementation checks.

### Training on the MacBook M4 Pro (24 GB)

Run from the project folder using the existing environment. Check Apple GPU compatibility first, then start six-hour training:

```bash
.venv-train/bin/python scripts/train_local.py --config configs/minimum_vitals_v9_6h.yaml --sampling lead_time --negative-sampling per_stay_head --prefix v9pshmac --device mps --check
.venv-train/bin/python scripts/train_local.py --config configs/minimum_vitals_v9_6h.yaml --sampling lead_time --negative-sampling per_stay_head --prefix v9pshmac
```

The runner selects Apple's MPS GPU automatically, uses float32, a batch size of 64 and four CPU threads, and keeps the Mac awake while running. Packed inputs and cached latents use memory-mapped files. The MPS allocation limit leaves room for macOS and CPU processing. Close memory-heavy apps before a full run. The runner uses the existing complete datasets; it performs no new BigQuery queries.

It trains Stage 1 TFT, Stage 2 with frozen Stage 1 latents and available lab features, LSTM, and the single-stage TFT. Each model uses all eligible windows, weighted binary cross-entropy, the nine forecast horizons, and validation-based checkpoint/threshold selection. The default is **one fixed configuration per model**, up to 30 epochs with early stopping. Use `--trials 10` for the full search when resources permit; the default does not replace the manuscript's hyperparameter-search experiment. Test evaluation stays deferred until the lookback and models are locked on validation.

The three-hour reconstruction-based comparison is deferred. Existing three-hour configs and bundles still describe the historical cohort and must be regenerated before a comparable run. Use `--models stage1` for the first model only, `--horizons 1 --models stage1` for the one-hour specialist pilot, and a new run prefix for new experiments. Always specify `--sampling lead_time` for the current head protocol.

Logs are in `artifacts/training_logs/mac6h_local.log` and `mac3h_local.log`; checkpoints are in `runs/mac6h-*-main/` and `runs/mac3h-*-main/`. Resolved configurations are saved in `artifacts/local_configs/`. Stage 2 caches are in `artifacts/mac6h-stage1_cache/` and `mac3h-stage1_cache/`. **Repeat the same command to resume from the last completed epoch.** An interrupted first epoch restarts; interrupted caches resume from completed, verified splits. Progress logs estimate remaining training time per epoch, excluding validation and caching. Full-cohort training can take substantial time; small device checks are not runtime or accuracy estimates.

Every completed epoch is retained as `epoch_001.pt`, `epoch_002.pt`, etc., including model/optimizer state, random states and that epoch's train/validation losses. `best.pt` is still selected by minimum balanced validation BCE; `last.pt` is used for resume. Checkpoints are replaced atomically after successful serialization. At 30 epochs, retaining all four models' full checkpoints requires roughly 1 GB per history, plus the best/last files. Alternative metrics can be compared on validation using the retained weights; define and document any revised selection rule before final test evaluation. A process already running must be restarted from its completed-epoch checkpoint to load this update; earlier unsaved epochs cannot be reconstructed.

MPS model paths were verified on this machine with real-data forward/backward/optimizer checks for both histories and a small synthetic checkpoint/cache/Stage 2 workflow. Tensor layout and attention-device handling retain the TFT architecture; validation totals accumulate in float64 on CPU because MPS does not support float64. Unsupported operators may use PyTorch's CPU fallback. See [PyTorch MPS](https://docs.pytorch.org/docs/2.8/notes/mps.html) and [MPS environment variables](https://docs.pytorch.org/docs/2.8/mps_environment_variables.html).

### Data preparation

The current generation reuses checksum-verified local exports and needs no new BigQuery download:

```bash
# The v8 raw reconstruction and patient split are reused unchanged.
.venv-train/bin/sepsis-run --config configs/minimum_vitals_v9_6h.yaml prepare
.venv-train/bin/sepsis-run --config configs/minimum_vitals_v9_6h.yaml pack
.venv-train/bin/python scripts/prepare_lead_time_data.py --config configs/minimum_vitals_v9_6h.yaml --lookback 6
```

`data/processed/sepsis_rerun_v9_minimum_vitals_charttime` is the intermediate rolling feature store. Train with the specialist root above, not its intermediate cumulative targets. Specialist feature arrays link to this store, so copying or packaging must include their resolved contents or dependencies.

## Labels before training exclusions

The pinned official SQL reconstruction contains **41,295 positive stays**, **53,142 operational negatives**, and **21 unknown stays** before filtering. All 32,899 precomputed positives are included with identical selected SOFA onset timestamps. The 8,396 additional positives are no longer a reserved challenge cohort. These are operational research labels, not clinician-adjudicated diagnoses. See [issue #2170](https://github.com/MIT-LCP/mimic-code/issues/2170) and the saved local comparison.

`data/raw/sepsis_rerun_v8_reconstructed_charttime/` contains the full cohort, separate positive/negative/unknown lists, selected infection and SOFA timestamps, eligibility reasons, patient splits, observation exports and checksummed manifests. The pinned SQL remains in `vendor/mimic-code/sepsis3.sql`; reconstruction uses versioned derived SOFA, not a new raw-data SOFA rebuild. The historical reserved observations are reused with strict complete-bin pre-onset cutoffs. Raw laboratory rows remain available for latency audits, while all model inputs obey prediction-time availability and pre-onset cutoffs.

The historical reservation files under `data/reserved/reconstruction_only/` and their manifests are retained for provenance. Their old exclusion policy is superseded for v8. Earlier reports and configs are preserved under `report/historical_precomputed_v7/` and `configs/pre_reconstructed_v8/`.

## Time and features

The primary `features.vital_availability: charttime` bins bedside observations by measurement time. This assumes a system can access those observations when measured; it is not evidence that every value was already entered into the retrospective EHR. Set `storetime` for a documentation-availability sensitivity run and use a different raw directory. Both timestamps are retained in aggregate provenance and documentation delays are audited. Prediction times are admission-aligned 30-minute bin ends, strictly before onset for positives.

Vital inputs include mean, standard deviation, last value, adjacent-bin change, log(1+count), observation and missingness flags, source embeddings, shock index and pulse pressure. Clipping follows draft Table 4. Counts are transformed once during packing. Patient-level partitions precede history/vital exclusions, and normalization uses training data only. LSTM fills missing physiology using only earlier observations inside its current encoder, preserving masks and zero before its first observation.

Labs use **storetime**, with charttime retained for latency checks. Latest available values expire independently after 24 hours. Valid results already available within 24 hours before ICU admission are included; missing or negative-delay results are audited and excluded from predictors. Labs are linked to the same hospital admission.

Stage 2 activates after the first valid lab result and predicts at every eligible 30-minute point afterward. It combines the latest nonexpired lab snapshot/masks with the **current** Stage 1 latent. Stage 1 weights are frozen, but its representation refreshes each bin. Expiry masks lab values rather than deactivating Stage 2. Before activation the combined workflow uses Stage 1.

## Lookback comparisons

The current primary requires a full **12 bins = 6 hours**. Six bins mean **3 hours**. Each of the seven required vitals must have at least one actual observation within the current 12-bin history. Measurements can occur in different bins, and other bins may be missing. Imputed values do not count. This applies to both stages and both outcome classes; a failing window is omitted while other qualifying windows from the stay remain eligible. History length is independent of the nine forecast horizons: 1, 2, 3, 4, 5, 6, 8, 10 and 12 hours.

`lookback_observed_eligibility.csv` reports actual vital-history coverage and prediction counts for 1, 2, 3, 6, 12 and 24 hours. Counts describe coverage; they cannot establish which lookback predicts best. Compare model performance using validation only, and report both each window's eligible population and a common evaluation population/timestamps.

The current minimum-data six-hour config is `configs/minimum_vitals_v9_6h.yaml`. A future three-hour config must reuse its raw export and preserved patient split, with a distinct processed path. Existing other-history configs are historical. Adults with total ICU stay 6 hours–30 days remain the model population; total ICU duration and pre-onset history duration are separate restrictions.

## Targets and forecast eligibility

The current specialist ranges are `(0,1], (1,2], (2,3], (3,4], (4,5], (5,6], (6,8], (8,10], (10,12]` hours before estimated onset. Positive stays supervise only their matching head; other heads are masked. Each positive stay has total weight one per head. Negative supervision comes only from negative stays, using every eligible rolling window with full follow-up before ICU discharge. See [the exact rules](report/lead_time_data_decision.md).

Cumulative targets remain only in the intermediate rolling store and historical experiments. The specialist preparation step replaces them before training. Neither onset, discharge, future labels nor eligibility masks are input features. All histories end strictly before onset for positives. Specialist rolling evaluation is still required before final model selection and held-out testing; the legacy cumulative evaluator rejects this protocol.

## Remote GPU training

**Use the v9 package; previous uploads are historical.** The current archive is `artifacts/sepsis_gpu_bundle_v9_per_stay_head.tar.gz`, with a matching `.sha256` file. Use [the v9 Kaggle notebook](notebooks/kaggle_v9_per_stay_head.ipynb) and [v9 setup instructions](notebooks/kaggle_v9_setup.md). Upload as a private dataset and keep the notebook private. CPU setup regenerates the exact audited specialist targets before GPU training. The notebook starts with the one-hour Stage 1 specialist and six-hour history, using two T4 GPUs, global batch 1,024, two workers per GPU, and 30 epochs without early stopping. Every epoch is saved. The six-hour specialist comparison is a separate run.

Outputs go to `/kaggle/working/sepsis_outputs`. The ten-hour budget is checked between epochs and does not shut down the GPU session. Saved notebook outputs can be attached to a new session to resume from the last completed epoch. No scientific GPU training is started by packaging. Rebuild the package locally with `.venv-train/bin/python scripts/package_v9_training.py` after any source changes.

The older platform and sequential-launch instructions below describe previous experiments; their defaults are not the current v9 pilot commands.

For Lightning AI Studio, upload the six-hour bundle and follow [the Studio instructions](notebooks/lightning_studio_setup.md). Set up dependencies on the free CPU machine with `bash scripts/setup_lightning.sh`, select one NVIDIA GPU, then run `bash scripts/run_lightning.sh --check` and `bash scripts/run_lightning.sh`. This launcher starts with Stage 1 only, one configuration, batch size 256 and the same 30-epoch/early-stopping rules. Use `--models stage2` after Stage 1; baselines, three-hour history and full searches are separate options. Lightning artifacts use `lit6h`/`lit3h` prefixes and remain separate from Mac runs. Monitor the actual credit balance and GPU rate; the advertised 80 hours depends on the introductory offer and chosen machine.

Upload and unpack the corrected bundle on your GPU resource. It contains code, processed data, the chosen config, notebook and official-table metadata and preserved SQL provenance; it excludes credentials and raw exports. No BigQuery access is needed remotely. Bundles for different lookbacks contain different processed directories and can be unpacked together.

The agreed training order is six-hour history first, followed by three-hour history. After unpacking both bundles, use the sequential launcher:

```bash
bash scripts/run_lookbacks_sequential.sh both
```

It finishes the six-hour validation searches before starting three-hour searches, stops if either workflow fails, and saves separate logs under `artifacts/training_logs/`. Use `6h-only` in place of `both` to finish the first history and defer the second. Checkpoints and caches use the distinct `onset6h` and `onset3h` prefixes. Repeating the commands resumes recorded training runs and reuses completed searches. Keep these files on persistent GPU storage. Actual run time depends on the GPU, number of windows and sequence length; each history's elapsed time is printed.

```bash
bash scripts/run_gpu.sh configs/run.yaml onset6h validation-only
# After also unpacking the three-hour comparison bundle:
bash scripts/run_gpu.sh configs/lookback_6bins.yaml onset3h validation-only
```

Compare the selected complete workflows on common validation timestamps:

```bash
python scripts/compare_lookbacks.py \
  --config configs/run.yaml --prefix onset6h \
  --config configs/lookback_6bins.yaml --prefix onset3h \
  --workflow
```

The comparison saves per-horizon validation metrics and selects by mean balanced BCE on identical patient/stay/timestamps. It never accesses test. Use the selected config and its prefix with phase `final` afterward.

The script installs training dependencies, verifies CUDA, searches ten settings for each model, and caches frozen Stage 1 representations. It defaults to validation-only searches. After selecting and locking the lookback on validation, rerun the selected configuration with the third argument `final` to evaluate selected checkpoints; completed searches are reused. It saves each lookback's runs/caches under a distinct prefix. The notebook `notebooks/remote_gpu_run.ipynb` provides interactive commands.

```bash
sepsis-run --config configs/run.yaml train --model stage1 --run-id onset6h-stage1
sepsis-run --config configs/run.yaml cache --checkpoint runs/onset6h-stage1/best.pt --output artifacts/onset6h-cache
sepsis-run --config configs/run.yaml train --model stage2 --run-id onset6h-stage2 --cache artifacts/onset6h-cache
```

TFT uses the actual PyTorch Forecasting backbone. The encoder contains the configured available history through t; one decoder step repeats the current snapshot and produces nine logits. No target, onset timestamp, future vital or unavailable lab is an input. Binary target normalization is disabled.

Training weights positive BCE terms separately per horizon. Checkpoint selection uses balanced validation BCE. Thresholds target validation sensitivity 0.80 and are locked before test evaluation. Evaluation includes common-grid and post-lab-grid metrics, patient-cluster bootstrap intervals, event sensitivity, warning lead time, false alarm episodes and Stage 1-to-Stage 2 transitions. GPU performance results and SHAP remain pending.

## Verification and reports

The cleanup inventory is `report/storage_cleanup_plan.json`; retained data checksums are in `report/storage_cleanup_protected_checksums.json`. Current six-hour and three-hour raw/processed data, reserved observations, credentials, original archive, code, manuscript and audit materials are retained. Only the two current known-onset GPU bundles remain. The cleanup script defaults to an inventory-only run and deletes only its explicit superseded-path list with `--execute`.

```bash
.venv-train/bin/python -m pytest -q
.venv-train/bin/python scripts/smoke_real_data.py
```

Tests cover timestamp boundaries, lab availability/expiry, full histories, categorical sources, count transformations, encoder-only filling, persistent patient partitions, both history variants, sequence models, frozen Stage 2 caching and workflow evaluation. Real-data CPU checks verify forward/backward paths without fitting publication models.

See `report/rerun_evidence.md`, the processed dataset's cohort/coverage/preflight reports, `report/sepsis_definition_review.md`, and `report/uci_sepsis_code_review.md`. Original manuscript numbers and earlier bundles do not constitute results for this corrected experiment.

References: [official sepsis query](https://github.com/MIT-LCP/mimic-code/blob/f968e7a9ea660351cfbc784e902e39c67da2b92a/mimic-iv/concepts/sepsis/sepsis3.sql), [MIMIC chart/store timestamps](https://mimic.mit.edu/docs/iv/modules/icu/chartevents.html).

Kaggle DDP: the [two-GPU guide](notebooks/kaggle_ddp_setup.md) explains the `run_kaggle_ddp.sh` launcher, global batch size (512 by default), two workers per GPU, exact masked loss reduction and separate run prefixes. The refreshed Kaggle notebook defaults to DDP; the original single-GPU launcher remains available.

For fixed-length DDP training, add `--no-early-stop` to complete all configured epochs while retaining the session budget and validation-selected `best.pt`. The flag can be added on resume under the same model configuration; stopping policy changes are recorded in the run’s `stopping_policy.jsonl`.
