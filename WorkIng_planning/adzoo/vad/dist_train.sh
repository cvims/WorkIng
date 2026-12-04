#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
PORT=${PORT:-28509}

RESUME_FROM="ckpts/vad_b2d_base.pth"
BASE_SAVE_DIR="$WORK_DIR_ROOT"
WORK_DIR=${BASE_SAVE_DIR}/$(echo ${CONFIG%.*} | sed -e "s/configs//g")/

if [ ! -d ${WORK_DIR}logs ]; then
    mkdir -p ${WORK_DIR}logs
fi

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --launcher pytorch ${@:3} --deterministic --work-dir $WORK_DIR --resume-from $RESUME_FROM