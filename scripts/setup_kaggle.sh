#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# An isolated environment avoids conflicts with Kaggle's other preinstalled packages.
SETUP_PYTHON="${KAGGLE_SETUP_PYTHON:-python3}"
if [[ ! -e .venv-kaggle ]]; then
  if "$SETUP_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info[:2] in [(3,11),(3,12)] else 1)'; then
    "$SETUP_PYTHON" -m venv .venv-kaggle
  else
    echo 'Installing an isolated Python 3.12 for the pinned training stack.'
    # Keep bootstrap tools, interpreter and caches in scratch storage, outside saved outputs.
    BOOTSTRAP_DIR="$PWD/.kaggle-bootstrap"
    "$SETUP_PYTHON" -m pip install --target "$BOOTSTRAP_DIR" uv
    export UV_PYTHON_INSTALL_DIR="$BOOTSTRAP_DIR/python"
    export UV_CACHE_DIR="$BOOTSTRAP_DIR/cache"
    PYTHONPATH="$BOOTSTRAP_DIR${PYTHONPATH:+:$PYTHONPATH}" "$SETUP_PYTHON" -m uv venv --python 3.12 --seed .venv-kaggle
  fi
fi
PYTHON=.venv-kaggle/bin/python
"$PYTHON" -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)], "Existing .venv-kaggle must use Python 3.11/3.12"'
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu126
"$PYTHON" -m pip install -c configs/lightning_constraints.txt -e '.[train]'
"$PYTHON" -m pip check
mkdir -p artifacts/kaggle_setup
"$PYTHON" -m pip freeze > artifacts/kaggle_setup/environment.txt
"$PYTHON" -c 'import torch,pytorch_forecasting; assert torch.version.cuda is not None; print("torch:",torch.__version__,"forecasting:",pytorch_forecasting.__version__)'
