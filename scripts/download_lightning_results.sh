#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RESULT_PREFIX="${1:-lit6h}"
if [[ ! "$RESULT_PREFIX" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo 'Use a simple history prefix, for example lit6h or lit3h.' >&2
  exit 2
fi
mkdir -p artifacts
RESULT_FILES=()
for item in runs/"$RESULT_PREFIX"-* artifacts/training_logs/"$RESULT_PREFIX"_local.log \
  artifacts/local_configs/"$RESULT_PREFIX".yaml artifacts/"$RESULT_PREFIX"_local_training.json \
  artifacts/"$RESULT_PREFIX"_device_check.json artifacts/lightning_setup; do
  [[ -e "$item" ]] || continue
  # Large latent caches are reproducible from Stage 1 and the current dataset.
  RESULT_FILES+=("$item")
done
if [[ ${#RESULT_FILES[@]} -eq 0 ]]; then
  echo 'No results found for that prefix.' >&2
  exit 2
fi
RESULT_ARCHIVE="artifacts/${RESULT_PREFIX}_results.tar.gz"
tar -czf "$RESULT_ARCHIVE" "${RESULT_FILES[@]}"
echo "Download from the Studio file browser: $RESULT_ARCHIVE"
echo 'Frozen latent caches remain in the Studio and are not in this results archive.'
