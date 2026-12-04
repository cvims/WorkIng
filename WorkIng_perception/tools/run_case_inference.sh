#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
# Set the GPUs to use for all jobs.
# GPUS is derived automatically from the number of IDs in CUDA_VISIBLE_DEVICES.
# ---------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)

# Root directory where all results land
RESULTS_ROOT="work_dirs/case_analysis"

run_job() {
    local TRAIN_DIR="$1"
    local CONFIG="$2"
    local OUT_NAME="$3"
    

    # --- auto-discover best checkpoint ---
    local CKPT
    CKPT=$(find "${TRAIN_DIR}" -maxdepth 1 -name "best_*.pth" | head -1)
    if [ -z "${CKPT}" ]; then
        echo "ERROR: no best_*.pth checkpoint found in ${TRAIN_DIR}"
        exit 1
    fi

    local WORK_DIR="${RESULTS_ROOT}/${OUT_NAME}"
    local JSON_PREFIX="${WORK_DIR}/results_nusc"
    mkdir -p "${WORK_DIR}"

    echo ""
    echo "================================================================"
    echo "  TRAIN_DIR  : ${TRAIN_DIR}"
    echo "  CONFIG     : $(basename "${CONFIG}")"
    echo "  CKPT       : $(basename "${CKPT}")"
    echo "  GPUs       : ${GPUS} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
    echo "  per-sample : ${JSON_PREFIX}.json"
    echo "  work-dir   : ${WORK_DIR}/<timestamp>/"
    echo "================================================================"

    bash "${SCRIPT_DIR}/dist_test.sh" \
        "${CONFIG}" \
        "${CKPT}" \
        "${GPUS}" \
        --work-dir "${WORK_DIR}" \
        --cfg-options test_evaluator.jsonfile_prefix="${JSON_PREFIX}"

    local STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo ""
        echo "ERROR: job failed (exit ${STATUS})"
        echo "  TRAIN_DIR : ${TRAIN_DIR}"
        echo "  OUT       : ${WORK_DIR}"
        exit ${STATUS}
    fi
}

# ===========================================================================
# Fill in TRAIN_DIR and OUT_NAME for each job.
# Example:
#   run_job \
#       "work_dirs/camera-only/petr/train_dici_day" \
#       "PETR/WDC/day"
# ===========================================================================

run_job \
    "work_dirs/lidar-only/centerpoint/train_dici_day" \
    "configs/CenterPoint/day/test_eval_di_day_centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py" \
    "CenterPoint/day"

run_job \
    "work_dirs/lidar-only/centerpoint/train_dici_night" \
    "configs/CenterPoint/night/test_eval_di_night_centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py" \
    "CenterPoint/night"

run_job \
    "work_dirs/camera-only/petr/train_dici_day" \
    "configs/PETR/day/test_eval_di_day_petr_vovnet_gridmask_p4_960x384-nus-working.py" \
    "PETR/day"

run_job \
    "work_dirs/camera-only/petr/train_dici_night" \
    "configs/PETR/night/test_eval_di_night_petr_vovnet_gridmask_p4_960x384-nus-working.py" \
    "PETR/night"

run_job \
    "work_dirs/camera_lidar_fusion/bevfusion/train_dici_day" \
    "configs/BEVFusion/day/test_eval_di_day_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py" \
    "BEVFusion/day"

run_job \
    "work_dirs/camera_lidar_fusion/bevfusion/train_dici_night" \
    "configs/BEVFusion/night/test_eval_di_night_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py" \
    "BEVFusion/night"

echo ""
echo "All jobs done. Results saved under: ${RESULTS_ROOT}"
