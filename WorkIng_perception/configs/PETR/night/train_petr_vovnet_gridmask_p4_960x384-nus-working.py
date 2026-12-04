# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = [
    './night_petr_vovnet_gridmask_p4_960x384-nus-working.py'
]


data_root = 'data/nuscenes-working/night/'

mean=[34.02669461, 40.88143143, 43.71425076]
std=[21.27352702, 23.91500977, 24.8232915]

model = dict(
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=mean,
        std=std,
        bgr_to_rgb=False,
        pad_size_divisor=32),
)

img_norm_cfg = dict(
    mean=mean,
    std=std,
    to_rgb=False)


db_sampler = dict(
    data_root=data_root,
    info_path=data_root + 'nuscenes-working_dbinfos_train.pkl'
)

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
    )
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
    )
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
    )
)

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_val.pkl'
)

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl'
)
