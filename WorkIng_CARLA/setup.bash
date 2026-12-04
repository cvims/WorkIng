#!/bin/bash
export WORK_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
export CARLA_ROOT=$CARLA_ROOT
# export CARLA_ROOT=$CARLA_ROOT
# export CARLA_ROOT=$CARLA_ROOT
# export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export SCENARIO_RUNNER_ROOT="${WORK_DIR}/scenario_runner_autopilot"
export LEADERBOARD_ROOT="${WORK_DIR}/leaderboard_autopilot"
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla":"${SCENARIO_RUNNER_ROOT}":"${LEADERBOARD_ROOT}"::${PYTHONPATH}