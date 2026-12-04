# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = [
    './train_petr_vovnet_gridmask_p4_960x384-nus-working.py'
]

data_root = 'data/nuscenes-working/night/'
class_names = [
    'car', 'truck', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian'
]

metainfo = dict(version='v1.0-test',
                classes=class_names)

model = dict(
    pts_bbox_head=dict(
        num_classes=len(class_names),
        bbox_coder=dict(num_classes=len(class_names)),
    ),
)

db_sampler = dict(
    data_root=data_root,
    info_path=data_root + 'nuscenes-working_dbinfos_test.pkl'
)

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=metainfo
    )
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=metainfo
    )
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=metainfo
    )
)

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl'
)

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl'
)
