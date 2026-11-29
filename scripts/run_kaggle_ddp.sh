#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${KAGGLE_TRAIN_PYTHON:-.venv-kaggle/bin/python}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
"$PYTHON" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()>=2, "Enable GPU T4 x2"; print([torch.cuda.get_device_name(i) for i in range(2)])'
exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_distributed.py "$@"
