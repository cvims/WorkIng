# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = [
    './train_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e-nus-working-3d.py'
]

data_root = 'data/nuscenes-working/day/'
class_names = [
    'car', 'truck', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian'
]
metainfo = dict(version='v1.0-test',
                classes=class_names)

db_sampler = dict(
    data_root=data_root,
    info_path=data_root + 'nuscenes-working_dbinfos_test.pkl'
)


val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=metainfo)
    )
test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=metainfo)
    )

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl')

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl')
