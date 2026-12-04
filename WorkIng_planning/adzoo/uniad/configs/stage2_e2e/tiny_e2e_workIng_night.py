# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

_base_ = ["./_base_tiny_e2e_workIngPlanning.py"]

# re-declare variables needed by pipeline/data dicts
from adzoo.uniad.configs._base_.name_mapping import NameMapping as _CARLA_NameMapping
# Local copy (not the shared CARLA file, which tiny_e2e_carla.py also uses and where
# 'bicycle' is a distinct class): real-world day/night data has too few bicycles to
# train a separate class, so fold them into 'motorcycle' instead of dropping them.
NameMapping = dict(_CARLA_NameMapping)
NameMapping['bicycle'] = 'motorcycle'
occflow_grid_conf = {
    'xbound': [-50.0, 50.0, 0.5],
    'ybound': [-50.0, 50.0, 0.5],
    'zbound': [-10.0, 10.0, 20.0],
}
class_names = [
'car','truck','bus','trailer','barrier','motorcycle','pedestrian'
]

# _base_tiny_e2e_workIngPlanning.py bakes num_classes/vehicle_id_list/group_id_list from its
# own (CARLA, 9-class) class_names at base-file exec time, before this file's class_names
# override above takes effect, so those derived fields must be re-overridden here explicitly.
# New indices: 0=car 1=truck 2=bus 3=trailer 4=barrier 5=motorcycle 6=pedestrian.
# group_id_list must stay at exactly 3 groups: it indexes into the pretrained
# data/others/b2d_motion_anchor_infos_mode6.pkl anchor set, which has 3 groups baked in
# (vehicle-like / two-wheeler / pedestrian) — only which class ids map to which group changes.
model = dict(
    num_classes=len(class_names),
    loss_cfg=dict(num_classes=len(class_names)),
    pts_bbox_head=dict(
        num_classes=len(class_names),
        bbox_coder=dict(num_classes=len(class_names)),
    ),
    motion_head=dict(
        num_classes=len(class_names),
        vehicle_id_list=[0, 1, 2, 3],       # car, truck, bus, trailer
        group_id_list=[[0, 1, 2, 3], [5], [6]],  # vehicles / motorcycle / pedestrian
        # Real-vehicle data is 5 Hz and sample_interval=5 -> 1.0 s per trajectory step
        # (the default 0.5 s is for 10 Hz CARLA). Highway traffic reaches ~56 m/s, above the
        # default 35 m/s hard speed bound which makes the smoother infeasible.
        smoother_cfg=dict(dt=1.0, max_speed=70.0),
    ),
)

img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
bev_h_ = 100
bev_w_ = 100
queue_length = 3
predict_steps = 12
fut_steps = 4
past_steps = 4
eval_cfg = {
            "dist_ths": [0.5, 1.0, 2.0, 4.0],
            "dist_th_tp": 2.0,
            "min_recall": 0.1,
            "min_precision": 0.1,
            "mean_ap_weight": 5,
            "class_names":['car','truck','bus','trailer','barrier','motorcycle','pedestrian'],
            "tp_metrics":['trans_err', 'scale_err', 'orient_err', 'vel_err'],
            "err_name_maping":{'trans_err': 'mATE','scale_err': 'mASE','orient_err': 'mAOE','vel_err': 'mAVE','attr_err': 'mAAE'},
            "class_range":{'_delete_':True,'car':(50,50),'truck':(50,50),'bus':(50,50),'trailer':(50,50),'barrier':(30,30),'motorcycle':(40,40),'pedestrian':(40,40)}
            }
input_modality = dict(
    use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=True
)
patch_size = [102.4, 102.4]
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

# dataset settings
dataset_type = "WorkIngPlanning_E2E_Dataset"
dataset_root = "$PLANNING_DATASET_ROOT/night_clean"
data_root = f"{dataset_root}/data"
info_root = f"{dataset_root}/info"
map_root = None
map_file = None
file_client_args = dict(backend="disk")
ann_file_train = info_root + "/working-planing_infos_train.pkl"
ann_file_val = info_root + "/working-planing_infos_val.pkl"
ann_file_test = info_root + "/working-planing_infos_val.pkl"

train_pipeline = [
    dict(type="LoadMultiViewImageFromFilesInCeph", to_float32=True, file_client_args=file_client_args, img_root=data_root),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(
        type="LoadAnnotations3D_E2E",
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False,
        with_vis_token=False,
        with_future_anns=True,  # occ_flow gt
        with_ins_inds_3d=True,  # ins_inds
        ins_inds_add_1=True,    # ins_inds start from 1
    ),

    dict(type='GenerateOccFlowLabels',
         grid_conf=occflow_grid_conf,
         ignore_index=255,
         only_vehicle=True,
         filter_invisible=False,
         all_classes = class_names,
         vehicle_classes = ['car','truck','bus','trailer','motorcycle'],
         plan_classes = ['car','truck','bus','trailer','motorcycle','pedestrian'],
         ),

    dict(type="ObjectRangeFilterTrack", point_cloud_range=point_cloud_range),
    dict(type="ObjectNameFilterTrack", classes=class_names),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type="DefaultFormatBundle3D", class_names=class_names),
    dict(
        type="CustomCollect3D",
        keys=[
            "gt_bboxes_3d",
            "gt_labels_3d",
            "gt_inds",
            "img",
            "timestamp",
            "l2g_r_mat",
            "l2g_t",
            "gt_fut_traj",
            "gt_fut_traj_mask",
            "gt_past_traj",
            "gt_past_traj_mask",
            "gt_sdc_bbox",
            "gt_sdc_label",
            "gt_sdc_fut_traj",
            "gt_sdc_fut_traj_mask",
            "gt_lane_labels",
            "gt_lane_bboxes",
            "gt_lane_masks",
             # Occ gt
            "gt_segmentation",
            "gt_instance",
            "gt_centerness",
            "gt_offset",
            "gt_flow",
            "gt_backward_flow",
            "gt_occ_has_invalid_frame",
            "gt_occ_img_is_valid",
            # gt future bbox for plan
            "gt_future_boxes",
            "gt_future_labels",
            # planning
            "sdc_planning",
            "sdc_planning_mask",
            "command",
        ],
    ),
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFilesInCeph', to_float32=True,
            file_client_args=file_client_args, img_root=data_root),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(type='LoadAnnotations3D_E2E',
         with_bbox_3d=False,
         with_label_3d=False,
         with_attr_label=False,
         with_vis_token=False,
         with_future_anns=True,
         with_ins_inds_3d=False,
         ins_inds_add_1=True, # ins_inds start from 1
         ),
    dict(type='GenerateOccFlowLabels',
         grid_conf=occflow_grid_conf,
         ignore_index=255,
         only_vehicle=True,
         filter_invisible=False,
         all_classes = class_names,
         vehicle_classes = ['car','truck','bus','trailer','motorcycle'],
         plan_classes = ['car','truck','bus','trailer','motorcycle','pedestrian'],
         ),
    dict(
        type="MultiScaleFlipAug3D",
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type="DefaultFormatBundle3D", class_names=class_names, with_label=False
            ),
            dict(
                type="CustomCollect3D", keys=[
                                            "img",
                                            "timestamp",
                                            "l2g_r_mat",
                                            "l2g_t",
                                            "gt_lane_labels",
                                            "gt_lane_bboxes",
                                            "gt_lane_masks",
                                            "gt_segmentation",
                                            "gt_instance",
                                            "gt_centerness",
                                            "gt_offset",
                                            "gt_flow",
                                            "gt_backward_flow",
                                            "gt_occ_has_invalid_frame",
                                            "gt_occ_img_is_valid",
                                            # planning
                                            "sdc_planning",
                                            "sdc_planning_mask",
                                            "command",
                                        ]
            ),
        ],
    ),
]

inference_only_pipeline = [
    dict(type='LoadMultiViewImageFromFilesInCeph', to_float32=True,
            file_client_args=file_client_args, img_root=data_root),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="PadMultiViewImage", size_divisor=32),
    dict(
        type="MultiScaleFlipAug3D",
        img_scale=(1600, 900),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type="DefaultFormatBundle3D", class_names=class_names, with_label=False
            ),
            dict(
                type="CustomCollect3D", keys=[
                                            "img",
                                            "timestamp",
                                            "l2g_r_mat",
                                            "l2g_t",
                                            "command",
                                        ]
            ),
        ],
    ),
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        # GT-only context frames from before / after each chunk (see mmcv/datasets/data_utils/context_frames.py):
        # future / past trajectory labels are not cut at the chunk border. Note that the labels of the last
        # train frames of a chunk then cover the following (val / test) period; set False to avoid that.
        use_ext_frames=True,
        data_root=data_root,
        ann_file=ann_file_train,
        pipeline=train_pipeline,
        classes=class_names,
        name_mapping=NameMapping,
        frame_period=0.2,   # real-vehicle data is 5 Hz (only used to label the evaluation tables)
        map_root=map_root,
        map_file=map_file,
        modality=input_modality,
        patch_size=patch_size,
        bev_size=(bev_h_, bev_w_),
        queue_length=queue_length,
        predict_frames=predict_steps,
        past_frames=past_steps,
        future_frames=fut_steps,
        point_cloud_range=point_cloud_range,
        box_type_3d="LiDAR",
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=ann_file_val,
        pipeline=test_pipeline,
        name_mapping=NameMapping,
        frame_period=0.2,   # real-vehicle data is 5 Hz (only used to label the evaluation tables)
        map_root=map_root,
        map_file=map_file,
        bev_size=(bev_h_, bev_w_),
        predict_frames=predict_steps,
        past_frames=past_steps,
        future_frames=fut_steps,
        classes=class_names,
        modality=input_modality,
        samples_per_gpu=1,
        point_cloud_range=point_cloud_range,
        eval_cfg=eval_cfg,
        box_type_3d="LiDAR",
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=ann_file_val,
        pipeline=test_pipeline,
        name_mapping=NameMapping,
        frame_period=0.2,   # real-vehicle data is 5 Hz (only used to label the evaluation tables)
        map_root=map_root,
        map_file=map_file,
        bev_size=(bev_h_, bev_w_),
        predict_frames=predict_steps,
        past_frames=past_steps,
        future_frames=fut_steps,
        classes=class_names,
        modality=input_modality,
        samples_per_gpu=1,
        point_cloud_range=point_cloud_range,
        eval_cfg=eval_cfg,
        box_type_3d="LiDAR",
    ),
    shuffler_sampler=dict(type="DistributedGroupSampler"),
    nonshuffler_sampler=dict(type="DistributedSampler"),
)

total_epochs = 15
evaluation = dict(interval=2, pipeline=test_pipeline)
runner = dict(type="EpochBasedRunner", max_epochs=total_epochs)

load_from = "ckpts/uniad_tiny_b2d.pth"
