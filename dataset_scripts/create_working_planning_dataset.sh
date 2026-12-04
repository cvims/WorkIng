#!/bin/bash
# create_working_planning_dataset.sh
#
# Generates WorkIng planning pkl files from raw sensor data and writes them
# into a unified planning_dataset layout:
#
#   {PLANNING_DATASET_ROOT}/{seq_name}/
#       data/  →  symlink to actual sensor data
#       info/
#           working-planing_infos_train.pkl
#           working-planing_infos_val.pkl
#
# Usage (from any directory):
#   export PLANNING_DATASET_ROOT=/path/to/planning_dataset     # output root
#   export CARLA_DATASET_ROOT=/path/to/WorkIng-CARLA          # for SEQ_NAME=carla
#   export HIGHWAY_DATASET_ROOT=/path/to/WorkIng-Highway      # for SEQ_NAME=day|night
#   SEQ_NAME=day   bash dataset_scripts/create_working_planning_dataset.sh
#   SEQ_NAME=carla bash dataset_scripts/create_working_planning_dataset.sh
#
# Optional env overrides:
#   LOG_DIR   — directory for log files (default: <repo>/tmp)
#
# SEQ_NAME options: carla | day | night (or any split name)
#
# NOTE (real-vehicle pipeline):
#   utils/common.py imports rospy at module level.
#   Source a ROS environment before running the real-vehicle branch:
#       source /opt/ros/<distro>/setup.bash

set -e
set -u
set -o pipefail

# ── Move into dataset_scripts/ so all python paths work ───────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

SEQ_NAME="${SEQ_NAME:-carla}"  # ['carla' | 'day' | 'night']
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/../tmp}"
mkdir -p "$LOG_DIR"

# ── Unified output root ────────────────────────────────────────────────────────
PLANNING_DATASET_ROOT="${PLANNING_DATASET_ROOT:?export PLANNING_DATASET_ROOT=/path/to/planning_dataset first}"

# ── CARLA pipeline ─────────────────────────────────────────────────────────────
if [ "$SEQ_NAME" == "carla" ]; then
    CARLA_DATASET_ROOT="${CARLA_DATASET_ROOT:?export CARLA_DATASET_ROOT=/path/to/WorkIng-CARLA first}"
    NUM_WORKERS=128
    SPLIT_NAME="v1_train_val.json"

    SEQ_DIR="${PLANNING_DATASET_ROOT}/carla"
    mkdir -p "${SEQ_DIR}/info"

    # Create data/ symlink pointing at the raw sensor data
    if [ ! -e "${SEQ_DIR}/data" ]; then
        ln -s "${CARLA_DATASET_ROOT}/data" "${SEQ_DIR}/data"
        echo "Created symlink: ${SEQ_DIR}/data → ${CARLA_DATASET_ROOT}/data"
    fi

    LOG="${LOG_DIR}/planning_carla.log"
    exec > >(tee -a "$LOG") 2>&1

    echo "=========================================="
    echo "CARLA planning pipeline started: $(date)"
    echo "=========================================="

    echo "=== Generating planning pkl (CARLA) ==="
    python data_conversion/carla_conversion/generate_working-planning_pkl.py \
        --root      "$CARLA_DATASET_ROOT" \
        --out_dir   "${SEQ_DIR}/info" \
        --splitfile "$SPLIT_NAME" \
        --workers   "$NUM_WORKERS"

# ── Real-vehicle pipeline ──────────────────────────────────────────────────────
else
    ROOT_PATH="${HIGHWAY_DATASET_ROOT:?export HIGHWAY_DATASET_ROOT=/path/to/WorkIng-Highway first}"
    RAW_DATA_PATH="${ROOT_PATH}/rosbags_converted"
    SPLIT_PATH="${ROOT_PATH}/splits"
    DATA_PATH="${SPLIT_PATH}/${SEQ_NAME}"
    SPLIT_JSON="${SPLIT_PATH}/${SEQ_NAME}_split.json"

    SEQ_DIR="${PLANNING_DATASET_ROOT}/${SEQ_NAME}"
    mkdir -p "${SEQ_DIR}/info"

    # Create data/ symlink pointing at the split directory
    if [ ! -e "${SEQ_DIR}/data" ]; then
        ln -s "${DATA_PATH}" "${SEQ_DIR}/data"
        echo "Created symlink: ${SEQ_DIR}/data → ${DATA_PATH}"
    fi

    LOG="${LOG_DIR}/planning_${SEQ_NAME}.log"
    exec > >(tee -a "$LOG") 2>&1

    echo "=========================================="
    echo "Real-vehicle planning pipeline started: $(date)"
    echo "SEQ_NAME=${SEQ_NAME}"
    echo "=========================================="

    # Step 1a — create split directories if the perception pipeline hasn't run yet.
    if [ ! -d "${DATA_PATH}/train" ] && [ ! -d "${DATA_PATH}/val" ]; then
        echo "=== Split directories not found — running create_sequences_from_annotation_file.py ==="
        python data_conversion/highway_conversion/create_sequences_from_annotation_file.py \
            --data-path  "${RAW_DATA_PATH}" \
            --sequence-name "$SEQ_NAME" \
            --out-path   "$SPLIT_PATH" \
            --seed 42
    else
        echo "=== Split directories already exist: ${DATA_PATH} — skipping sequence split ==="
    fi

    # Step 1b — (re-)generate split JSON from the current directory layout.
    echo "=== Generating split JSON: ${SPLIT_JSON} ==="
    python data_conversion/highway_conversion/create_split_json.py \
        --data-path "${DATA_PATH}" \
        --out       "${SPLIT_JSON}"

    # Step 2 — generate planning pkl
    echo "=== Generating planning pkl (real vehicle, ${SEQ_NAME}) ==="
    python data_conversion/highway_conversion/create_working-planning_realvehicle.py \
        --dataset_root "${SEQ_DIR}/data" \
        --split_json   "${SPLIT_JSON}" \
        --out_dir      "${SEQ_DIR}/info" \
        --workers      "${NUM_WORKERS:-32}" \
        --full_sequence_dir "${RAW_DATA_PATH}/${SEQ_NAME}" \
        --ext_past 24 --ext_future 64
fi

echo "=========================================="
echo "Planning pipeline complete: $(date)"
echo "Output: ${SEQ_DIR}/info"
echo "=========================================="
