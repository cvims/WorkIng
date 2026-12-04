# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./night_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py']

# --- dataset roots ---
data_root = 'data/nuscenes-working/night/'
data_root_driving = 'data/nuscenes-driving/night/'

# --- shared settings ---
class_names = [
    'car', 'truck', 'bus', 'trailer',
    'barrier', 'motorcycle', 'bicycle', 'pedestrian'
]
metainfo = dict(classes=class_names)
dataset_type = 'NuScenesWorkIngDataset'
input_modality = dict(use_lidar=True, use_camera=True)
backend_args = None
point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
final_dim = [384, 960]
epochs = 50

data_prefix = dict(
    pts='samples/middle_lidar',
    front_left_camera='samples/front_left_camera',
    front_right_camera='samples/front_right_camera',
    back_right_camera='samples/back_right_camera',
    back_left_camera='samples/back_left_camera',
    left_camera='samples/left_camera',
    right_camera='samples/right_camera',
    sweeps='sweeps/middle_lidar')

# BEVFusion lidar-cam has no ObjectSample — same pipeline for both datasets
train_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=backend_args),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=1,
        load_dim=5,
        use_dim=5,
        pad_empty_sweeps=True,
        remove_close=True,
        backend_args=backend_args),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    dict(
        type='ImageAug3D',
        final_dim=final_dim,
        resize_lim=[0.5, 0.65],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[-5.4, 5.4],
        rand_flip=True,
        is_train=True),
    dict(
        type='BEVFusionGlobalRotScaleTrans',
        rot_range=[-0.3925, 0.3925],
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0, 0, 0]),
    dict(type='BEVFusionRandomFlip3D'),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(
        type='GridMask',
        use_h=True,
        use_w=True,
        max_epoch=epochs,
        rotate=1,
        offset=False,
        ratio=0.5,
        mode=1,
        prob=0.0,
        fixed_prob=True),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
            'gt_bboxes', 'gt_labels'
        ],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats'
        ])
]

# --- merged train dataloader ---
train_dataloader = dict(
    _delete_=True,
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='ConcatDataset',
        ignore_keys=['dataset'],
        datasets=[
            dict(
                type='CBGSDataset',
                dataset=dict(
                    type=dataset_type,
                    data_root=data_root,
                    ann_file='nuscenes-working_infos_train.pkl',
                    pipeline=train_pipeline,
                    metainfo=metainfo,
                    modality=input_modality,
                    test_mode=False,
                    data_prefix=data_prefix,
                    use_valid_flag=True,
                    box_type_3d='LiDAR')),
            dict(
                type='CBGSDataset',
                dataset=dict(
                    type=dataset_type,
                    data_root=data_root_driving,
                    ann_file='nuscenes-driving_infos_train.pkl',
                    pipeline=train_pipeline,
                    metainfo=metainfo,
                    modality=input_modality,
                    test_mode=False,
                    data_prefix=data_prefix,
                    use_valid_flag=True,
                    box_type_3d='LiDAR')),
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

load_from="work_dirs/camera_lidar_fusion/bev_fusion/train_di_night/best_NuScenesDrivIng_metric_pred_instances_3d_NuScenes_DrivIng_NDS_epoch_18_v2.pth"