#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${LIGHTNING_TRAIN_PYTHON:-.venv-lightning/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo 'Environment missing. On the CPU Studio run: bash scripts/setup_lightning.sh' >&2
  exit 2
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
if [[ "${1:-}" != --help && "${1:-}" != -h ]]; then
  "$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA GPU detected. Select one NVIDIA GPU in the Studio machine selector.')
device=torch.cuda.get_device_properties(0)
print('CUDA device:',device.name,'; memory:',round(device.total_memory/2**30,1),'GiB; torch:',torch.__version__)
PY
fi
# Later CLI arguments override these defaults. CUDA is enforced last.
# Prefix differs from the Mac runs and uses the existing validation-only runner.
exec "$PYTHON" -u scripts/train_local.py --prefix lit --batch-size 256 --models stage1 "$@" --device cuda
