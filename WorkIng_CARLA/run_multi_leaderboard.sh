#!/bin/bash
BASE_PORT=60000
BASE_TM_PORT=80000
BASE_CHECKPOINT_ENDPOINT=failed_routes
BASE_ROUTES=leaderboard_autopilot/data/WorkIng-CARLA/${BASE_CHECKPOINT_ENDPOINT}
TEAM_AGENT=team_code/datagen_agent.py

CKPT_PATH=$BENCH2DRIVE_CKPT_PATH
TEAM_CONFIG=$WORKING_ROOT/WorkIng_planning/adzoo/uniad/configs/stage2_e2e/tiny_e2e_workIng.py+${CKPT_PATH}/uniad_tiny_b2d.pth

PLANNER_TYPE=traj
ALGO=expert

SAVE_DIR=$CARLA_DATASET_ROOT
SAVE_PATH=${SAVE_DIR}/data/${BASE_CHECKPOINT_ENDPOINT}
CHECKPOINT_PATH=${SAVE_DIR}/results/${ALGO}_${PLANNER_TYPE}

if [ ! -d "${CHECKPOINT_PATH}" ]; then
    mkdir ${CHECKPOINT_PATH}
    echo -e "\033[32m Directory ${CHECKPOINT_PATH} created. \033[0m"
else
    echo -e "\033[32m Directory ${CHECKPOINT_PATH} already exists. \033[0m"
fi

echo -e "**************\033[36m Please Manually adjust GPU or TASKS_PER_GPU \033[0m **************"
GPU_RANK_LIST=(0 1 2 3)
TASKS_PER_GPU=2   # set to 1 for 1 task/gpu, 2 for 2 tasks/gpu, etc.
num_gpus=${#GPU_RANK_LIST[@]}
num_tasks=$((num_gpus * TASKS_PER_GPU))

# Check if the split_xml script needs to be executed
if [ ! -f "${BASE_ROUTES}_${ALGO}_${PLANNER_TYPE}_split_done.flag" ]; then
    echo -e "****************************\033[33m Attention \033[0m ****************************"
    echo -e "\033[33m Running split_xml.py \033[0m"
    python tools/split_xml.py $BASE_ROUTES $num_tasks $ALGO $PLANNER_TYPE
    touch "${BASE_ROUTES}_${ALGO}_${PLANNER_TYPE}_split_done.flag"
    echo -e "\033[32m Splitting complete. Flag file created. \033[0m"
else
    echo -e "\033[32m Splitting already done. \033[0m"
fi
echo -e "\033[32m GPU_RANK_LIST: ${GPU_RANK_LIST[*]} \033[0m"
echo -e "\033[32m TASKS_PER_GPU: $TASKS_PER_GPU  (total tasks: $num_tasks) \033[0m"
echo -e "***********************************************************************************"

for ((j=0; j<num_tasks; j++)); do
    GPU_RANK=${GPU_RANK_LIST[$((j % num_gpus))]}
    PORT=$((BASE_PORT + j * 150))
    TM_PORT=$((BASE_TM_PORT + j * 150))
    ROUTES="${BASE_ROUTES}_${j}_${ALGO}_${PLANNER_TYPE}.xml"
    CHECKPOINT_ENDPOINT="${CHECKPOINT_PATH}/${BASE_CHECKPOINT_ENDPOINT}_${j}.json"
    echo -e "\033[32m ALGO: $ALGO \033[0m"
    echo -e "\033[32m PLANNER_TYPE: $PLANNER_TYPE \033[0m"
    echo -e "\033[32m TASK_ID: $j  (GPU $GPU_RANK) \033[0m"
    echo -e "\033[32m PORT: $PORT \033[0m"
    echo -e "\033[32m TM_PORT: $TM_PORT \033[0m"
    echo -e "\033[32m CHECKPOINT_ENDPOINT: $CHECKPOINT_ENDPOINT \033[0m"
    echo -e "\033[32m GPU_RANK: $GPU_RANK \033[0m"
    echo -e "\033[32m bash leaderboard/scripts/run_evaluation.sh $PORT $TM_PORT $ROUTES $TEAM_AGENT $TEAM_CONFIG $CHECKPOINT_ENDPOINT $SAVE_PATH $PLANNER_TYPE $GPU_RANK \033[0m"
    echo -e "***********************************************************************************"
    # bash -e leaderboard_autopilot/scripts/run_evaluation.sh $PORT $TM_PORT $ROUTES $TEAM_AGENT $TEAM_CONFIG $CHECKPOINT_ENDPOINT $SAVE_PATH $PLANNER_TYPE $GPU_RANK 2>&1 > ${BASE_ROUTES}_${j}_${ALGO}_${PLANNER_TYPE}.log &
    bash -e leaderboard_autopilot/scripts/recode_routes.sh $PORT $TM_PORT $ROUTES $TEAM_AGENT $TEAM_CONFIG $CHECKPOINT_ENDPOINT $SAVE_PATH $PLANNER_TYPE $GPU_RANK 2>&1 > ${BASE_ROUTES}_${j}_${ALGO}_${PLANNER_TYPE}.log &
    sleep 5
done
wait
