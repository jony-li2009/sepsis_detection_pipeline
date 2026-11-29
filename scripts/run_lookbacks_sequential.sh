#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Both searches use validation only. Compare histories before final test evaluation.
TRAINING_ORDER="${1:-both}"
if [[ "$TRAINING_ORDER" != "both" && "$TRAINING_ORDER" != "6h-only" ]]; then
  echo 'Usage: bash scripts/run_lookbacks_sequential.sh [both|6h-only]' >&2
  exit 2
fi
mkdir -p artifacts/training_logs

run_history() {
  local config="$1" prefix="$2"
  local started=$SECONDS
  echo "Starting $prefix validation searches; log: artifacts/training_logs/$prefix.log"
  bash scripts/run_gpu.sh "$config" "$prefix" validation-only 2>&1 |
    tee -a "artifacts/training_logs/$prefix.log"
  echo "$prefix validation searches completed in $((SECONDS-started)) seconds."
}

run_history configs/rerun.yaml onset6h
if [[ "$TRAINING_ORDER" == "both" ]]; then
  run_history configs/lookback_6bins.yaml onset3h
  echo 'Both histories completed. Compare validation results before choosing a history for final test evaluation.'
else
  echo 'Six-hour searches completed. Start three-hour searches later with: bash scripts/run_gpu.sh configs/lookback_6bins.yaml onset3h validation-only'
fi
