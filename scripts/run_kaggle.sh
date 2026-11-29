#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${KAGGLE_TRAIN_PYTHON:-.venv-kaggle/bin/python}"
if [[ ! -x "$PYTHON" ]]; then echo 'Run bash scripts/setup_kaggle.sh first.' >&2; exit 2; fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
if [[ "${1:-}" != --help && "${1:-}" != -h ]]; then
  "$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "Enable GPU T4 x2 in Notebook Settings"; print("Using one GPU:",torch.cuda.get_device_name(0))'
fi
exec "$PYTHON" -u scripts/train_local.py --prefix kg --batch-size 256 --models stage1 --session-hours 10 "$@" --device cuda
