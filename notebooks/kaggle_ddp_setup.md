# Train on both Kaggle T4 GPUs

The DDP runner uses one process per GPU, with two data-loader workers per process by default. Start with global batch 512 (256 per GPU). If memory and throughput allow, benchmark global batch 1024 (512 per GPU). Keep the learning rate unchanged initially and compare validation; larger batches change optimizer updates and convergence, so do not assume identical results or double the speed.

The default prefix is `kgddp6h`, separate from the current `kg6h` experiment. Batch size means the global total. Resume requires the same global batch, number of ranks, workers and model settings. A larger-batch DDP run starts a separate experiment from scratch; it does not silently load the current single-GPU run. Preserve its completed checkpoints before stopping that run. Do not launch another trainer while it is still running.

## Update an existing uploaded bundle

Create a private Kaggle dataset containing `artifacts/kaggle_ddp_code_update.tar.gz` and its matching checksum, and attach it to your current notebook. Kaggle normally expands archives. After workspace preparation, and before launching a new trainer, run:

```python
from pathlib import Path
import runpy
helpers = list(Path('/kaggle/input').rglob('apply_sepsis_ddp_update.py'))
assert len(helpers) == 1, 'Attach the expanded DDP code update dataset.'
runpy.run_path(str(helpers[0]))['apply_update'](
    helpers[0].parent, Path('/kaggle/temp/sepsis_project'))
```

The helper verifies every file against the included manifest before copying code. It does not change training data, runs or checkpoints. The editable environment sees the new module without reinstalling dependencies. The patch also includes the Python-version setup fix and updated notebook template.

Run the real-data two-GPU check in a new cell:

```python
import subprocess
project = '/kaggle/temp/sepsis_project'
subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--check',
                '--batch-size', '512', '--workers', '2'], cwd=project, check=True)
```

After all four paths pass, benchmark actual full-size batches before committing GPU hours:

```python
for batch in [512, 1024]:
    subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--benchmark-steps', '20',
                    '--batch-size', str(batch), '--workers', '2'], cwd=project, check=True)
```

Compare **windows per second**, not seconds per step, because the batches differ in size. Benchmark updates are temporary and discarded; no scientific checkpoints are saved. If batch 1024 runs out of memory, keep 512. The short device check uses only 16 rows and does not establish full-batch memory capacity. If trying four workers per rank, benchmark them separately; more workers may be slower or exceed host memory.

Then train:

```python
subprocess.run(['bash', 'scripts/run_kaggle_ddp.sh', '--lookback', '6',
                '--models', 'stage1', '--batch-size', '512', '--workers', '2',
                '--session-hours', '10', '--no-early-stop'], cwd=project, check=True)
```

To benchmark batch 1024, choose a new prefix (`--prefix kgddpb1024`) before training. Check CUDA memory and actual windows per second. Setup/checks consume GPU session time; the epoch budget cannot guarantee the first epoch or finalization finishes before the platform limit.

## Fresh and saved runs

The refreshed full bundles include DDP. The updated notebook has `USE_DDP=True`, global batch 512 and two workers per GPU. For an existing older data bundle, keep the update cell above after workspace preparation in any saved notebook run, and replace its launch cell with the DDP command. A clean saved run also needs the updated setup script or the existing Python 3.12 replacement setup cell.

Outputs: `/kaggle/working/sepsis_outputs/runs/kgddp6h-stage1-main/` and `/kaggle/working/sepsis_outputs/artifacts/training_logs/kgddp6h_ddp.log`. Save/download these before stopping interactive execution. To continue a saved session, attach its output version and restore it using the existing notebook `RESUME_INPUT` workflow.

DDP keeps the same horizon-wise weighted BCE as a single global batch, including missing horizon targets. Validation totals combine all ranks before computing balanced BCE. Every real training/validation row appears exactly once per epoch; tiny final batches use zero-validity dummy rows for synchronization. Memmaps reopen in spawned workers rather than serializing whole arrays into each worker. All completed epochs retain full model/optimizer and per-rank RNG state; saved model weights remain compatible with inference and Stage 2 caching. Stage 2 requires completed DDP Stage 1 selection; use `--models stage2` with the same prefix and configuration afterward. Model/lookback selection and thresholds remain validation-only; test evaluation stays deferred.

[PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html).

## Train all configured epochs

Add `--no-early-stop` to the DDP training command to complete all 30 epochs. The 10-hour session budget still pauses between completed epochs, and all epoch checkpoints are retained. `best.pt` still uses minimum balanced validation BCE; `last.pt` is the final/resume state. The updated notebook defaults to `EARLY_STOPPING=False`.

This runtime policy can change on resume without altering the model configuration or requiring a new prefix. It is recorded in `stopping_policy.jsonl` and new checkpoints. Existing runs which already ended through early stopping can also resume to their original 30-epoch limit with this flag. Old final selection and thresholds are invalidated during continuation and fitted again afterward; completed Stage 1 extension requires rebuilding any cache or Stage 2 model tied to its old selected weights if the selected checkpoint changes.

An already running process continues using its imported code and original stopping policy. Apply the updated code after it pauses or ends, then repeat the same command with `--no-early-stop`. Do not raise the epoch limit or change batch size/worker count to disable stopping. No process is stopped automatically.
