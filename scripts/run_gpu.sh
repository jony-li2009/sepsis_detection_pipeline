#!/usr/bin/env bash
set -euo pipefail
# Supply a config and a unique prefix when comparing lookback windows.
RERUN_CONFIG="${1:-configs/rerun.yaml}"
RUN_PREFIX="${2:-onset6h}"
EXPERIMENT_PHASE="${3:-validation-only}"
if [[ "$EXPERIMENT_PHASE" != "validation-only" && "$EXPERIMENT_PHASE" != "final" ]]; then
  echo 'Phase must be validation-only or final' >&2
  exit 2
fi
python -m pip install -e '.[train]'
python -c 'import torch; assert torch.cuda.is_available(), "A CUDA GPU is required for the full experiment"; print(torch.cuda.get_device_name())'
export CUBLAS_WORKSPACE_CONFIG=:4096:8
sepsis-rerun --config "$RERUN_CONFIG" search --model stage1 --prefix "$RUN_PREFIX-stage1" --trials 10
STAGE1_RUN=$(python - "$RUN_PREFIX" <<'PY'
import json,sys
print(json.load(open('runs/'+sys.argv[1]+'-stage1-search.json'))['selected_run'])
PY
)
CACHE_PATH="artifacts/$RUN_PREFIX-stage1_cache"
sepsis-rerun --config "$RERUN_CONFIG" cache --checkpoint "runs/$STAGE1_RUN/best.pt" --output "$CACHE_PATH"
sepsis-rerun --config "$RERUN_CONFIG" search --model stage2 --prefix "$RUN_PREFIX-stage2" --trials 10 --cache "$CACHE_PATH"
sepsis-rerun --config "$RERUN_CONFIG" search --model lstm --prefix "$RUN_PREFIX-lstm" --trials 10
sepsis-rerun --config "$RERUN_CONFIG" search --model single_tft --prefix "$RUN_PREFIX-single_tft" --trials 10
STAGE2_RUN=$(python - "$RUN_PREFIX" <<'PY'
import json,sys
print(json.load(open('runs/'+sys.argv[1]+'-stage2-search.json'))['selected_run'])
PY
)
LSTM_RUN=$(python - "$RUN_PREFIX" <<'PY'
import json,sys
print(json.load(open('runs/'+sys.argv[1]+'-lstm-search.json'))['selected_run'])
PY
)
TFT_RUN=$(python - "$RUN_PREFIX" <<'PY'
import json,sys
print(json.load(open('runs/'+sys.argv[1]+'-single_tft-search.json'))['selected_run'])
PY
)
if [[ "$EXPERIMENT_PHASE" == "validation-only" ]]; then
  echo 'Validation searches complete. Select the lookback on validation before rerunning this command with phase final.'
  exit 0
fi
sepsis-rerun --config "$RERUN_CONFIG" evaluate --checkpoint "runs/$STAGE1_RUN/best.pt"
sepsis-rerun --config "$RERUN_CONFIG" evaluate --checkpoint "runs/$LSTM_RUN/best.pt"
sepsis-rerun --config "$RERUN_CONFIG" evaluate --checkpoint "runs/$TFT_RUN/best.pt"
sepsis-rerun --config "$RERUN_CONFIG" evaluate --checkpoint "runs/$STAGE2_RUN/best.pt" --cache "$CACHE_PATH"
sepsis-rerun --config "$RERUN_CONFIG" evaluate-workflow --stage1 "runs/$STAGE1_RUN/best.pt" --stage2 "runs/$STAGE2_RUN/best.pt" --cache "$CACHE_PATH"
sepsis-rerun --config "$RERUN_CONFIG" report
