# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./tiny_e2e_carla.py']
# Smoke test only — disable checkpoint loading so no pretrained weights are needed
load_from = None
