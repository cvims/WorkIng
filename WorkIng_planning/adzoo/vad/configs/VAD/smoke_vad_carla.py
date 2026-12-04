# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./VAD_base_e2e_carla.py']
# Smoke test only — disable all checkpoint/pretrained loading
load_from = None
model = dict(pretrained=None)
