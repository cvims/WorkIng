# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ["./_base_VAD_base_workIngPlanning.py"]

# re-declare variables needed by pipeline/data dicts
from adzoo.vad.configs._base_.name_mapping import NameMapping
point_cloud_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
img_norm_cfg = dict(
   mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
class_names = [
'car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian','others'
]
eval_cfg = {
            "dist_ths": [0.5, 1.0, 2.0, 4.0],
            "dist_th_tp": 2.0,
            "min_recall": 0.1,
            "min_precision": 0.1,
            "mean_ap_weight": 5,
            "class_names":['car','van','truck','bicycle','traffic_sign','traffic_cone','traffic_light','pedestrian'],
            "tp_metrics":['trans_err', 'scale_err', 'orient_err', 'vel_err'],
            "err_name_maping":{'trans_err': 'mATE','scale_err': 'mASE','orient_err': 'mAOE','vel_err': 'mAVE','attr_err': 'mAAE'},
            "class_range":{'car':(50,50),'van':(50,50),'truck':(50,50),'bicycle':(40,40),'traffic_sign':(30,30),'traffic_cone':(30,30),'traffic_light':(30,30),'pedestrian':(40,40)}
            }
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)
bev_h_ = 200
bev_w_ = 200
queue_length = 4
past_frames = 2
future_frames = 6
map_fixed_ptsnum_per_gt_line = 20

# dataset settings
dataset_type = "WorkIngPlanning_VAD_Dataset"
dataset_root = "$PLANNING_DATASET_ROOT/day"
data_root = f"{dataset_root}/data"
info_root = f"{dataset_root}/info"
map_root = None
map_file = None
file_client_args = dict(backend="disk")
ann_file_train = info_root + "/working-planing_infos_train.pkl"
ann_file_val = info_root + "/working-planing_infos_val.pkl"
ann_file_test = info_root + "/working-planing_infos_val.pkl"

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='RandomScaleImageMultiViewImage', scales=[0.8]),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='VADFormatBundle3D', class_names=class_names, with_ego=True),
    dict(type='CustomCollect3D',
         keys=['gt_bboxes_3d', 'gt_labels_3d', 'img', 'ego_his_trajs','gt_attr_labels','ego_fut_trajs', 'ego_fut_masks', 'ego_fut_cmd', 'ego_lcf_feat'])
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=True),
    dict(type='VADObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='VADObjectNameFilter', classes=class_names),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='RandomScaleImageMultiViewImage', scales=[0.8]),
            dict(type='PadMultiViewImage', size_divisor=32),
            dict(type='VADFormatBundle3D', class_names=class_names, with_label=False, with_ego=True),
            dict(type='CustomCollect3D',
                 keys=['gt_bboxes_3d', 'gt_labels_3d', 'img', 'fut_valid_flag',
                       'ego_his_trajs', 'ego_fut_trajs', 'ego_fut_masks', 'ego_fut_cmd',
                       'ego_lcf_feat','gt_attr_labels'])])
]

inference_only_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='RandomScaleImageMultiViewImage', scales=[0.8]),
            dict(type='PadMultiViewImage', size_divisor=32),
            dict(type='VADFormatBundle3D', class_names=class_names, with_label=False, with_ego=True),
            dict(type='CustomCollect3D', keys=['img', 'ego_fut_cmd'])])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=6,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=ann_file_train,
        pipeline=train_pipeline,
        classes=class_names,
        name_mapping=NameMapping,
        map_root=map_root,
        map_file=map_file,
        modality=input_modality,
        bev_size=(bev_h_, bev_w_),
        queue_length=queue_length,
        past_frames=past_frames,
        future_frames=future_frames,
        point_cloud_range=point_cloud_range,
        polyline_points_num=map_fixed_ptsnum_per_gt_line,
        box_type_3d='LiDAR',
        ),
    val=dict(type=dataset_type,
            data_root=data_root,
            ann_file=ann_file_val,
            pipeline=test_pipeline,
            classes=class_names,
            name_mapping=NameMapping,
            map_root=map_root,
            map_file=map_file,
            modality=input_modality,
            bev_size=(bev_h_, bev_w_),
            queue_length=queue_length,
            past_frames=past_frames,
            future_frames=future_frames,
            point_cloud_range=point_cloud_range,
            polyline_points_num=map_fixed_ptsnum_per_gt_line,
            eval_cfg=eval_cfg
            ),
    test=dict(type=dataset_type,
            data_root=data_root,
            ann_file=ann_file_val,
            pipeline=test_pipeline,
            classes=class_names,
            name_mapping=NameMapping,
            map_root=map_root,
            map_file=map_file,
            modality=input_modality,
            bev_size=(bev_h_, bev_w_),
            queue_length=queue_length,
            past_frames=past_frames,
            future_frames=future_frames,
            point_cloud_range=point_cloud_range,
            polyline_points_num=map_fixed_ptsnum_per_gt_line,
            eval_cfg=eval_cfg
            ),
    shuffler_sampler=dict(type='DistributedGroupSampler'),
    nonshuffler_sampler=dict(type='DistributedSampler')
)

total_epochs = 10
# override tot_epoch in model via deep merge
model = dict(pts_bbox_head=dict(tot_epoch=total_epochs))

evaluation = dict(interval=total_epochs, pipeline=test_pipeline, metric='bbox', map_metric='chamfer')
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
checkpoint_config = dict(interval=2, max_keep_ckpts=total_epochs)

load_from = "ckpts/vad_b2d_base.pth"
