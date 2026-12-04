# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./night_petr_vovnet_gridmask_p4_960x384-nus-working.py']

# --- dataset roots ---
data_root = 'data/nuscenes-working/night/'
data_root_driving = 'data/nuscenes-driving/night/'

# --- shared settings ---
class_names = [
    'car', 'truck', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian'
]
metainfo = dict(classes=class_names)
dataset_type = 'NuScenesWorkIngDataset'
input_modality = dict(use_camera=True)
backend_args = None
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

ida_aug_conf = {
    'resize_lim': (0.5, 0.65),
    'final_dim': (384, 960),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 1080,
    'W': 1920,
    'rand_flip': True,
}

# PETR uses no ObjectSample — same pipeline for both datasets
train_pipeline = [
    dict(
        type='LoadMultiViewImageFromFiles',
        to_float32=True,
        backend_args=backend_args),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='ResizeCropFlipImage', data_aug_conf=ida_aug_conf, training=True),
    dict(
        type='PhotoMetricDistortionMultiView',
        brightness_delta=32,
        contrast_range=(0.6, 1.4),
        saturation_range=(0.6, 1.4),
        hue_delta=18),
    dict(
        type='GlobalRotScaleTransImage',
        rot_range=[-0.3925, 0.3925],
        translation_std=[0, 0, 0],
        scale_ratio_range=[0.95, 1.05],
        reverse_angle=False,
        training=True),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'img', 'gt_bboxes', 'gt_bboxes_labels', 'attr_labels',
            'gt_bboxes_3d', 'gt_labels_3d', 'centers_2d', 'depths'
        ])
]

model = dict(
    pts_bbox_head=dict(
        num_classes=len(class_names),
        bbox_coder=dict(num_classes=len(class_names)),
    ),
)

data_prefix = dict(
    pts='samples/middle_lidar',
    front_left_camera='samples/front_left_camera',
    front_right_camera='samples/front_right_camera',
    back_left_camera='samples/back_left_camera',
    back_right_camera='samples/back_right_camera',
    left_camera='samples/left_camera',
    right_camera='samples/right_camera')

# --- merged train dataloader (no CBGSDataset for PETR) ---
train_dataloader = dict(
    _delete_=True,
    batch_size=12,
    num_workers=12,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        ignore_keys=['dataset'],
        datasets=[
            dict(
                type=dataset_type,
                data_root=data_root,
                ann_file='nuscenes-working_infos_train.pkl',
                data_prefix=data_prefix,
                pipeline=train_pipeline,
                box_type_3d='LiDAR',
                metainfo=metainfo,
                test_mode=False,
                modality=input_modality,
                use_valid_flag=True,
                backend_args=backend_args),
            dict(
                type=dataset_type,
                data_root=data_root_driving,
                ann_file='nuscenes-driving_infos_train.pkl',
                data_prefix=data_prefix,
                pipeline=train_pipeline,
                box_type_3d='LiDAR',
                metainfo=metainfo,
                test_mode=False,
                modality=input_modality,
                use_valid_flag=True,
                backend_args=backend_args),
        ]))

# --- val/test stay on nuscenes-working/night/ only ---
val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_val.pkl',
        metainfo=metainfo))

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=metainfo))

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_val.pkl')

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl')

load_from = 'work_dirs/camera-only/petr/train_di_night/best_NuScenesDrivIng_metric_pred_instances_3d_NuScenes_DrivIng_NDS_epoch_9.pth'
