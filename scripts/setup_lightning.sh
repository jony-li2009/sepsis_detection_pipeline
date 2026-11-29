#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != Linux ]]; then
  echo 'Run this setup in the Lightning Linux Studio, while on CPU.' >&2
  exit 2
fi
SETUP_PYTHON="${LIGHTNING_SETUP_PYTHON:-}"
if [[ -z "$SETUP_PYTHON" ]]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)]' 2>/dev/null; then
      SETUP_PYTHON="$candidate"
      break
    fi
  done
fi
if [[ -z "$SETUP_PYTHON" ]]; then
  echo 'Python 3.11/3.12 required. On the CPU Studio run: conda install -y python=3.12; then retry.' >&2
  exit 2
fi
"$SETUP_PYTHON" -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)], "Use Python 3.11 or 3.12"'
CUDA_WHEEL="${SEPSIS_CUDA_WHEEL:-cu126}"
if [[ "$CUDA_WHEEL" != cu126 && "$CUDA_WHEEL" != cu128 && "$CUDA_WHEEL" != cu129 ]]; then
  echo 'SEPSIS_CUDA_WHEEL must be cu126, cu128 or cu129.' >&2
  exit 2
fi
if [[ ! -e .venv-lightning ]]; then
  "$SETUP_PYTHON" -m venv .venv-lightning
elif [[ ! -x .venv-lightning/bin/python ]]; then
  echo 'Existing .venv-lightning is not a usable Linux environment.' >&2
  exit 2
fi
PYTHON=.venv-lightning/bin/python
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install 'torch==2.8.0' --index-url "https://download.pytorch.org/whl/$CUDA_WHEEL"
"$PYTHON" -m pip install -c configs/lightning_constraints.txt -e '.[train]'
"$PYTHON" -m pip check
mkdir -p artifacts/lightning_setup
"$PYTHON" -m pip freeze > artifacts/lightning_setup/environment.txt
"$PYTHON" - <<'PY'
import json,sys,torch,pytorch_forecasting,lightning
from pathlib import Path
record={'python':sys.version,'torch':torch.__version__,'cuda_build':torch.version.cuda,
        'pytorch_forecasting':pytorch_forecasting.__version__,'lightning':lightning.__version__}
assert torch.version.cuda is not None, 'The installed torch wheel has no CUDA support'
Path('artifacts/lightning_setup/environment.json').write_text(json.dumps(record,indent=2)+'\n')
print(record)
print('Setup complete. Switch the Studio to one NVIDIA GPU, then run: bash scripts/run_lightning.sh --check')
PY
