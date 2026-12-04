# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ['./day_centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py']

# --- dataset roots ---
data_root = 'data/nuscenes-working/day/'
data_root_driving = 'data/nuscenes-driving/day/'

# --- shared settings (must be redefined since base vars are not in scope) ---
point_cloud_range = [-54, -54, -5.0, 54, 54, 3.0]
class_names = [
    'car', 'truck', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian'
]
data_prefix = dict(pts='samples/middle_lidar', img='', sweeps='sweeps/middle_lidar')
dataset_type = 'NuScenesWorkIngDataset'
backend_args = None

# --- db_samplers ---
db_sampler_working = dict(
    data_root=data_root,
    info_path=data_root + 'nuscenes-working_dbinfos_train.pkl',
    rate=1.0,
    prepare=dict(
        filter_by_difficulty=[-1],
        filter_by_min_points=dict(
            car=5, truck=5, bus=5, trailer=5,
            barrier=5, motorcycle=5, pedestrian=5)),
    classes=class_names,
    sample_groups=dict(
        car=2, truck=3, bus=4, trailer=6,
        barrier=2, motorcycle=6, pedestrian=2),
    points_loader=dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
        backend_args=backend_args),
    backend_args=backend_args)

db_sampler_driving = dict(
    data_root=data_root_driving,
    info_path=data_root_driving + 'nuscenes-driving_dbinfos_train.pkl',
    rate=1.0,
    prepare=dict(
        filter_by_difficulty=[-1],
        filter_by_min_points=dict(
            car=5, truck=5, bus=5, trailer=5,
            barrier=5, motorcycle=5, pedestrian=5)),
    classes=class_names,
    sample_groups=dict(
        car=2, truck=3, bus=4, trailer=6,
        barrier=2, motorcycle=6, pedestrian=2),
    points_loader=dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=[0, 1, 2, 3, 4],
        backend_args=backend_args),
    backend_args=backend_args)

# --- train pipelines (one per dataset, each with its own db_sampler) ---
train_pipeline_working = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=backend_args),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=1,
        use_dim=[0, 1, 2, 3, 4],
        pad_empty_sweeps=True,
        remove_close=True,
        backend_args=backend_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='ObjectSample', db_sampler=db_sampler_working),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.3925, 0.3925],
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0, 0, 0]),
    dict(
        type='RandomFlip3D',
        sync_2d=False,
        flip_ratio_bev_horizontal=0.5,
        flip_ratio_bev_vertical=0.5),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
]

train_pipeline_driving = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        backend_args=backend_args),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=1,
        use_dim=[0, 1, 2, 3, 4],
        pad_empty_sweeps=True,
        remove_close=True,
        backend_args=backend_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='ObjectSample', db_sampler=db_sampler_driving),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.3925, 0.3925],
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0, 0, 0]),
    dict(
        type='RandomFlip3D',
        sync_2d=False,
        flip_ratio_bev_horizontal=0.5,
        flip_ratio_bev_vertical=0.5),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(
        type='Pack3DDetInputs',
        keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
]

# --- merged train dataloader ---
train_dataloader = dict(
    _delete_=True,
    batch_size=12,
    num_workers=12,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type="ConcatDataset",
        ignore_keys=['dataset'],
        datasets=[
            dict(
                type='CBGSDataset',
                dataset=dict(
                    type=dataset_type,
                    data_root=data_root,
                    ann_file='nuscenes-working_infos_train.pkl',
                    pipeline=train_pipeline_working,
                    metainfo=dict(classes=class_names),
                    test_mode=False,
                    data_prefix=data_prefix,
                    use_valid_flag=True,
                    box_type_3d='LiDAR',
                    backend_args=backend_args)),
            dict(
                type='CBGSDataset',
                dataset=dict(
                    type=dataset_type,
                    data_root=data_root_driving,
                    ann_file='nuscenes-driving_infos_train.pkl',
                    pipeline=train_pipeline_driving,
                    metainfo=dict(classes=class_names),
                    test_mode=False,
                    data_prefix=data_prefix,
                    use_valid_flag=True,
                    box_type_3d='LiDAR',
                    backend_args=backend_args)),
        ]))

# --- val/test stay on nuscenes-working/day/ only ---
val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=dict(classes=class_names)))

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-working_infos_test.pkl',
        metainfo=dict(classes=class_names)))

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_val.pkl')

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-working_infos_test.pkl')
load_from = 'work_dirs/lidar-only/centerpoint/train_di_day/best_epoch_21_spconv_v2.pth'