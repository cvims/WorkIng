# Same env setup as run_leaderboard_local.sh, but launches the leaderboard
# evaluator under py-spy so we get a flamegraph of the entire run.
#
# Usage:
#   bash profile_leaderboard_local.sh
#
# The flamegraph is written to ${SAVE_DIR}/profile/datagen_flame_<timestamp>.svg.
# Open it in any browser. Width = total wall time spent in that call stack.
#
# Notes:
#   - py-spy spawns python3 itself, so no sudo / ptrace tweaks are needed.
#   - --threads captures the ThreadPoolExecutor save workers.
#   - --subprocesses follows child Python processes (the CARLA server is C++
#     and won't show up regardless — that's expected).
#   - --rate 100 = 100 samples/sec. Lower (50) if py-spy overhead becomes
#     visible; raise (200) for finer detail on short hot paths.
#   - Stop the run normally (Ctrl-C or it finishes); py-spy will then write
#     out the SVG. Don't kill -9 — that loses the flamegraph.

# 10.116.88.40
export CARLA_ROOT=$CARLA_ROOT

# 10.16.246.11
# export CARLA_ROOT=$CARLA_ROOT

export WORK_DIR="$(pwd -P)"
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla
export SCENARIO_RUNNER_ROOT=${WORK_DIR}/scenario_runner_autopilot
export LEADERBOARD_ROOT=${WORK_DIR}/leaderboard_autopilot
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla":"${SCENARIO_RUNNER_ROOT}":"${LEADERBOARD_ROOT}"::${PYTHONPATH}

export ROUTES_NAME=demo
export ROUTES=${WORK_DIR}/leaderboard_autopilot/data/WorkIng-CARLA/${ROUTES_NAME}.xml
export SAVE_DIR=$RESULTS_ROOT/expert

export TEAM_AGENT=${WORK_DIR}/team_code/datagen_agent.py
export TEAM_CONFIG=${CKPT_PATH}/tiny_e2e_workIng.py+${CKPT_PATH}/epoch_7.pth+${ROUTES_NAME}

export CHALLENGE_TRACK_CODENAME=SENSORS
export REPETITIONS=1
export RESUME=0
export SEED=42
export CHECKPOINT_ENDPOINT=${SAVE_DIR}/results/${ROUTES_NAME}.json
export DEBUG_ENV_AGENT=0
export RECORD=0
export DIRECT=1
export COMPILE=0
export TOWN=eval
export REPETITION=0
export DATAGEN=0
export TUNED_AIM_DISTANCE=0
export SLOWER=0
export UNCERTAINTY_WEIGHT=1
export STOP_AFTER_METER=-1
export SAVE_PATH=${SAVE_DIR}/data
export PORT=12345
export TM_PORT=1234
export DEBUG_CHALLENGE=1

export CUDA_VISIBLE_DEVICES=0

# --- profiling output ---
PROFILE_DIR=${SAVE_DIR}/profile
mkdir -p ${PROFILE_DIR}
STAMP=$(date +%Y%m%d_%H%M%S)
FLAME_SVG=${PROFILE_DIR}/datagen_flame_${STAMP}.svg
SPEEDSCOPE_JSON=${PROFILE_DIR}/datagen_${STAMP}.speedscope.json

echo "[profile] flamegraph -> ${FLAME_SVG}"
echo "[profile] speedscope -> ${SPEEDSCOPE_JSON}"

PY_SPY=py-spy
PYTHON=python3

# Use --format speedscope additionally if you want to upload to
# https://www.speedscope.app/ for an interactive view. We emit both.
${PY_SPY} record \
    --output ${FLAME_SVG} \
    --rate 100 \
    --threads \
    --subprocesses \
    -- ${PYTHON} ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator_local.py \
        --routes=${ROUTES} \
        --repetitions=${REPETITIONS} \
        --track=${CHALLENGE_TRACK_CODENAME} \
        --checkpoint=${CHECKPOINT_ENDPOINT} \
        --agent=${TEAM_AGENT} \
        --agent-config=${TEAM_CONFIG} \
        --debug=0 \
        --traffic-manager-seed=${SEED} \
        --record=${RECORD_PATH} \
        --resume=${RESUME} \
        --port=${PORT} \
        --timeout=100 \
        --traffic-manager-port=${TM_PORT}
