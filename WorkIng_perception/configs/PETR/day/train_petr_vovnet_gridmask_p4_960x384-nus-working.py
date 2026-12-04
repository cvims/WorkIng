# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = [
    './day_petr_vovnet_gridmask_p4_960x384-nus-working.py'
]

data_root = 'data/nuscenes-working/day/'

mean=[133.39681933, 134.46777097, 133.59565155]
std=[52.97550372, 39.42423722, 41.34866047]

class_names = [
    'car', 'truck', 'bus', 'trailer', 'barrier',
    'motorcycle', 'pedestrian'
]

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
