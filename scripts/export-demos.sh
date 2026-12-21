#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dataset_dir="${1:-runs/lerobot-demos-three-parts-$(date +%Y%m%d-%H%M%S)}"

./scripts/run-local.sh export \
    --run \
        runs/demos-50-20261220-224141 \
        runs/demos-parallel-20261220-231516 \
        runs/demos-part3-20261220-235725 \
    --dataset "$dataset_dir" \
    --repo-id local/so101-pick-place

echo "Dataset ready: $dataset_dir"
