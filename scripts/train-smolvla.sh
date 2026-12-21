#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
dataset_dir="${1:-${DATASET_DIR:-$root/runs/lerobot-demos}}"
output_dir="${2:-${OUTPUT_DIR:-$root/runs/smolvla-finetune-$(date +%Y%m%d-%H%M%S)}}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
model_dir="${SMOLVLA_BASE:-}"
train_bin="${LEROBOT_TRAIN_BIN:-}"

# Arrow caches can be as large as the image dataset. Keep them on the project
# volume rather than filling the system disk under ~/.cache/huggingface.
training_cache="${TRAIN_CACHE_DIR:-$root/data/cache/lerobot-training}"
export HF_HOME="$training_cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$root/data/cache/lerobot-training-datasets"
export XDG_CACHE_HOME="$training_cache/xdg"
physical_tmp="$training_cache/tmp"
export TORCH_HOME="$training_cache/torch"
export TRITON_CACHE_DIR="$training_cache/triton"
export CUDA_CACHE_PATH="$training_cache/cuda"
mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" \
    "$physical_tmp" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
physical_tmp="$(cd -- "$physical_tmp" && pwd -P)"
# multiprocessing binds sockets below TMPDIR; Linux limits their path to 107
# bytes. A short symlink keeps the socket address short and its storage on HDD.
short_tmp="${SO101_TMPDIR:-/tmp/so101-train-$UID}"
if (( ${#short_tmp} > 70 )); then
    echo "SO101_TMPDIR must be a short absolute path (at most 70 characters)." >&2
    exit 1
fi
if [[ "$short_tmp" != /* ]]; then
    echo "SO101_TMPDIR must be absolute: $short_tmp" >&2
    exit 1
fi
if [[ -L "$short_tmp" ]]; then
    if [[ "$(readlink -f -- "$short_tmp")" != "$physical_tmp" ]]; then
        echo "Temporary alias points elsewhere: $short_tmp; set SO101_TMPDIR to another short path." >&2
        exit 1
    fi
elif [[ -e "$short_tmp" ]]; then
    echo "Temporary alias already exists: $short_tmp; set SO101_TMPDIR to another short path." >&2
    exit 1
else
    ln -s -- "$physical_tmp" "$short_tmp"
fi
export TMPDIR="$short_tmp"
if [[ ! -w "$HF_DATASETS_CACHE" ]]; then
    echo "Dataset cache is not writable: $HF_DATASETS_CACHE" >&2
    exit 1
fi

if [[ ! -x "$train_bin" ]]; then
    echo "LeRobot trainer is not executable: $train_bin" >&2
    echo 'Set LEROBOT_TRAIN_BIN to the lerobot-train executable in your venv.' >&2
    exit 1
fi
if [[ ! -f "$model_dir/config.json" || ! -f "$model_dir/model.safetensors" ]]; then
    echo "SmolVLA checkpoint is missing config.json or model.safetensors: $model_dir" >&2
    exit 1
fi
if [[ ! -f "$dataset_dir/meta/info.json" || ! -d "$dataset_dir/data" ]]; then
    echo "Not a local LeRobot dataset (expected meta/info.json and data/): $dataset_dir" >&2
    exit 1
fi
if [[ -e "$output_dir" ]]; then
    echo "Output already exists; choose a new OUTPUT_DIR: $output_dir" >&2
    exit 1
fi

dataset_dir="$(cd -- "$dataset_dir" && pwd)"
mkdir -p "$(dirname -- "$output_dir")"

# This dataset has front and left_wrist views. SmolVLA can train with those two
# views; any checkpoint camera slot without a matching batch key is skipped.
rename_map='{"observation.images.front":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2"}'

exec "$train_bin" \
    --dataset.repo_id=local/so101-pick-place \
    --dataset.root="$dataset_dir" \
    --policy.path="$model_dir" \
    --policy.device="${DEVICE:-cuda}" \
    --policy.push_to_hub=false \
    --policy.empty_cameras=0 \
    --rename_map="$rename_map" \
    --output_dir="$output_dir" \
    --job_name=so101_smolvla_finetune \
    --steps="${STEPS:-20000}" \
    --batch_size="${BATCH_SIZE:-2}" \
    --num_workers="${NUM_WORKERS:-4}" \
    --save_freq="${SAVE_FREQ:-2000}" \
    --log_freq="${LOG_FREQ:-50}" \
    --wandb.enable=false \
    "$@"
