#!/bin/bash
set -e
set -u
set -o pipefail

# Usage (from any directory):
#   export CARLA_DATASET_ROOT=/path/to/WorkIng-CARLA          # for SEQ_NAME=carla
#   export HIGHWAY_DATASET_ROOT=/path/to/WorkIng-Highway      # for SEQ_NAME=day|night
#   SEQ_NAME=carla bash dataset_scripts/create_working_perception_dataset.sh

# ── Move into dataset_scripts/ so all python paths work ───────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

SEQ_NAME="${SEQ_NAME:-carla}"  # [day|night|carla]

# ── CARLA pipeline ─────────────────────────────────────────────────────────────
if [ "$SEQ_NAME" == "carla" ]; then
    CARLA_DATASET_ROOT="${CARLA_DATASET_ROOT:?export CARLA_DATASET_ROOT=/path/to/WorkIng-CARLA first}"
    VAL_MAP="Town13"
    NUM_WORKERS=128
    DOWNSAMPLE_STEP=1
    SPLIT_NAME="v1_train_val.json"

    LOG="${CARLA_DATASET_ROOT}/pipeline_full.log"
    exec > >(tee -a "$LOG") 2>&1

    echo "=========================================="
    echo "CARLA full pipeline started: $(date)"
    echo "=========================================="

    echo "=== Stages 1-3: split / convert / NuScenes ==="
    python data_conversion/carla_conversion/generate_working-perception_pkl.py \
        --dataset_root "$CARLA_DATASET_ROOT" \
        --split_name   "$SPLIT_NAME" \
        --val_map      "$VAL_MAP" \
        --num_workers  "$NUM_WORKERS" \
        --downsample_step "$DOWNSAMPLE_STEP"

    echo "=== Creating symlinks ==="
    cd ..
    CARLA_TARGET="${CARLA_DATASET_ROOT}/carla"
    mkdir -p ./data/nuscenes-working
    if [ -e "./data/nuscenes-working/${SEQ_NAME}" ]; then
        echo "Soft-link ./data/nuscenes-working/${SEQ_NAME} already exists. Skipping..."
    else
        ln -s "$CARLA_TARGET" "./data/nuscenes-working/${SEQ_NAME}"
    fi

# ── non-CARLA pipeline ─────────────────────────────────────────────────────────
else
    ROOT_PATH="${HIGHWAY_DATASET_ROOT:?export HIGHWAY_DATASET_ROOT=/path/to/WorkIng-Highway first}"
    DATA_PATH="${ROOT_PATH}/rosbags_converted"
    SPLIT_PATH="${ROOT_PATH}/splits"
    OUTPUT_PATH="${ROOT_PATH}/perception_dataset"

    echo "Creating sequences from annotation file..."
    python data_conversion/highway_conversion/create_sequences_from_annotation_file.py \
        --data-path "$DATA_PATH" \
        --sequence-name "$SEQ_NAME" \
        --out-path "$SPLIT_PATH" \
        --seed 42

    echo "Converting to nuScenes format..."
    python data_conversion/highway_conversion/create_nuscenes_format.py \
        --split-path ${SPLIT_PATH} \
        --sequence-name ${SEQ_NAME} \
        --use-multiprocessing \
        --target-nuscenes-folder ${OUTPUT_PATH}

    cd ..
    mkdir -p ./data/nuscenes-working
    if [ -d ./data/nuscenes-working/${SEQ_NAME} ]; then
        echo "Soft-link for ./data/nuscenes-working/${SEQ_NAME} already exists. Skipping..."
    else
        ln -s ${OUTPUT_PATH}/${SEQ_NAME} ./data/nuscenes-working/${SEQ_NAME}
    fi

    mkdir -p ./WorkIng_perception/data/nuscenes-working
    if [ -d ./WorkIng_perception/data/nuscenes-working/${SEQ_NAME} ]; then
        echo "Soft-link for ./WorkIng_perception/data/nuscenes-working/${SEQ_NAME} already exists. Skipping..."
    else
        ln -s ${OUTPUT_PATH}/${SEQ_NAME} ./WorkIng_perception/data/nuscenes-working/${SEQ_NAME}
    fi
fi

# ── create perception pkl (both pipelines) ─────────────────────────────────────
echo "=== create perception dataset ==="
cd WorkIng_perception
python tools/create_data.py nuscenes-working \
    --root-path ../data/nuscenes-working \
    --out-dir ../data/nuscenes-working \
    --subfolder ${SEQ_NAME}

echo "=========================================="
echo "Pipeline complete: $(date)"
echo "=========================================="
