# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./night_centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py']

data_root = 'data/nuscenes-working/night/'

train_dataloader = dict(
    dataset=dict(
        dataset=dict(
            data_root=data_root,
        )
    )
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root))

test_dataloader = dict(
    dataset=dict(
        data_root=data_root))

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_val.pkl')

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl')