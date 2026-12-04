# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./VAD_tiny_e2e_workIng_day.py']
# Smoke test only: log every iteration, never write checkpoints, no evaluation.
log_config = dict(interval=1)
checkpoint_config = dict(interval=1000)
evaluation = dict(interval=1000)
