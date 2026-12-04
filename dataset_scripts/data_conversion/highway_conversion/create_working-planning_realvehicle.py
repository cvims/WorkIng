#!/usr/bin/env python3
# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
create_working-planning_realvehicle.py

Converts real-vehicle sensor data (pre-processed by
create_sequences_from_annotation_file.py) into the WorkIng planning pkl format:

    {out_dir}/working-planing_infos_train.pkl
    {out_dir}/working-planing_infos_val.pkl

The output is directly loadable by B2D_E2E_Dataset and B2D_VAD_Dataset.

Expected input structure (per sequence chunk):
    {dataset_root}/{split}/{chunk}/
        annotations.json       — track-wise 3D object annotations
        calibration.json       — sensor calibration (cameras, LiDAR, ADMA, vehicle)
        timesync_info.csv      — per-frame file sync table
        vehicle_state/         — ADMA/INS JSON files (one per frame)
        middle_lidar/          — LiDAR point clouds (.npz)
        {camera_name}/         — undistorted camera images (.jpg)

gt_boxes column layout  (N × 9, float32):
    col 0–2 : box centre [cx, cy, cz] in LiDAR frame (metres)
    col 3–5 : dimensions [l, w, h]   (metres) — perception-compatible order
    col 6   : yaw (rad)  raw arctan2 of object heading in LiDAR frame
    col 7–8 : velocity [vx, vy] in LiDAR frame (m/s), Theil-Sen slope of world position over +-2 frames

Coordinate convention:
    vTl (lidar2ego)  = LiDAR → vehicle   (from calibration.json)
    cTv              = vehicle → camera   (from calibration.json; inv → cam2ego)
    gTv (ego2world)  = vehicle → ENU global (computed per frame from ADMA)
    world2lidar      = inv(vTl) @ inv(gTv)

Fields unavailable from raw sensor data (set to neutral defaults):
    brake / throttle / steer      → 0.0
    command_near / command_far    → 3  (CARLA straight-ahead command)
    command_near_xy / _far_xy     → zeros
    action_id                     → −1

NOTE: utils/common.py imports rospy at module level.
      Source a ROS environment before running this script.
"""

import os
import sys
import json
import pickle
import argparse
import multiprocessing
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

# ── Path setup ───────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DS_ROOT    = os.path.abspath(os.path.join(_SCRIPT_DIR, '..', '..'))   # dataset_scripts/
for _p in (_DS_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.common      import load_calibration_file, read_timesync_file   # needs ROS env
from utils.annotations import convert_labels_from_tracks_wise_to_timestamp_wise
from utils.adma        import load_adma_file_data
from create_nuscenes_format import calculate_gTv, get_nuscenes_object_types

# ── Filtering ─────────────────────────────────────────────────────────────────
MAX_DISTANCE    = 75.0   # m — skip boxes beyond this 2-D ego distance
FILTER_Z_THRESH = 10.0   # m — skip boxes more than this far above/below ego

# ── Track cleaning / kinematics ───────────────────────────────────────────────
# A track whose world position jumps faster than MAX_SPEED[cls] between two
# consecutive annotated frames is an association error (e.g. neighbouring
# barrier segments sharing an id). The track is split there and the later part
# gets a fresh id, so no GT trajectory contains a teleport.
MAX_SPEED = {'car': 70.0, 'truck': 50.0, 'trailer': 50.0, 'bus': 50.0,
             'motorcycle': 70.0, 'bicycle': 20.0, 'pedestrian': 8.0, 'barrier': 6.0}
SPLIT_ID_STRIDE = 1_000_000   # new_id = track_id + segment * SPLIT_ID_STRIDE
VEL_HALF_WINDOW = 2           # velocity = Theil-Sen slope over +-2 annotated frames

# ── Camera name mapping ───────────────────────────────────────────────────────
# Real-vehicle camera folder name → planning pkl sensor key (must contain 'CAM').
# The dataloaders iterate sensors and skip any key without 'CAM' in its name.
# Adjust this dict to match the physical arrangement of your vehicle's cameras.
REAL_CAM_TO_PLANNING_KEY = {
    'front_left_camera':  'CAM_FRONT_LEFT',
    'front_right_camera': 'CAM_FRONT_RIGHT',
    'left_camera':        'CAM_FRONT',       # no dedicated front cam — closest match
    'right_camera':       'CAM_BACK',        # no dedicated rear cam  — closest match
    'back_left_camera':   'CAM_BACK_LEFT',
    'back_right_camera':  'CAM_BACK_RIGHT',
}

# ── Class name mapping ────────────────────────────────────────────────────────
# NuScenes category string → 8 coarse planning class names (perception-compatible).
# Objects whose category maps to None are silently dropped.
NUSCENES_TO_COARSE = {
    'vehicle.car':              'car',
    'vehicle.truck':            'truck',
    'vehicle.bus.bendy':        'bus',
    'vehicle.bus.rigid':        'bus',
    'vehicle.trailer':          'trailer',
    'vehicle.bicycle':          'bicycle',
    'vehicle.motorcycle':       'motorcycle',
    'human.pedestrian.adult':   'pedestrian',
    'human.pedestrian.child':   'pedestrian',
    'movable_object.barrier':   'barrier',
    'animal':                   None,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Coordinate / kinematics helpers
# ═══════════════════════════════════════════════════════════════════════════════

def compute_temporal_kinematics(gTv_list, timestamps_ns):
    """
    Derive per-frame ego velocity, acceleration, and rotation rate from gTv matrices.

    Args:
        gTv_list       : list of N (4,4) vehicle-to-global transforms
        timestamps_ns  : list of N integer nanosecond timestamps

    Returns three (N, 3) float64 arrays, all in the vehicle frame:
        vel_arr       — velocity  (m/s)
        accel_arr     — acceleration  (m/s²)
        rot_rate_arr  — angular velocity (rad/s)
    """
    n            = len(gTv_list)
    vel_arr      = np.zeros((n, 3))
    accel_arr    = np.zeros((n, 3))
    rot_rate_arr = np.zeros((n, 3))

    # Velocity: first-order forward difference in world frame, rotated to vehicle frame
    for i in range(1, n):
        dt = (timestamps_ns[i] - timestamps_ns[i - 1]) / 1e9
        if dt <= 0:
            continue
        dp_world   = gTv_list[i][:3, 3] - gTv_list[i - 1][:3, 3]
        R_world2veh = gTv_list[i][:3, :3].T
        vel_arr[i]  = R_world2veh @ dp_world / dt

    # Acceleration: central difference
    for i in range(1, n - 1):
        dt = (timestamps_ns[i + 1] - timestamps_ns[i - 1]) / 2e9
        if dt <= 0:
            continue
        accel_arr[i] = (vel_arr[i + 1] - vel_arr[i - 1]) / (2.0 * dt)

    # Boundary fill (copy nearest valid estimate to avoid zero edges)
    if n > 1:
        vel_arr[0]    = vel_arr[1]
        accel_arr[0]  = accel_arr[1]
        accel_arr[-1] = accel_arr[-2]
        rot_rate_arr[0] = rot_rate_arr[1]

    # Rotation rate from relative rotation between consecutive frames
    for i in range(1, n):
        dt = (timestamps_ns[i] - timestamps_ns[i - 1]) / 1e9
        if dt <= 0:
            continue
        # R_rel maps frame i-1 to frame i in vehicle frame
        R_rel = gTv_list[i][:3, :3].T @ gTv_list[i - 1][:3, :3]
        rot_rate_arr[i] = Rotation.from_matrix(R_rel).as_rotvec() / dt

    return vel_arr, accel_arr, rot_rate_arr


def build_sensor_infos(calib, gTv, vTl, timesync, frame_idx, seq_rel_path, split):
    """
    Assemble the `sensors` sub-dict for one frame.

    Returned keys:
        'LIDAR_TOP'       : {lidar2ego (4,4),  world2lidar (4,4)}
        'CAM_FRONT' etc.  : {cam2ego (4,4), intrinsic (3,3),
                             world2cam (4,4), data_path str}

    Calibration conventions:
        vTl     = LiDAR → vehicle         (lidar2ego)
        cTv     = vehicle → camera        (ego→sensor; inv gives cam2ego)
        gTv     = vehicle → global (ENU)
        world2lidar = inv(vTl) @ inv(gTv)
        world2cam   = cTv @ inv(gTv)
    """
    world2ego   = np.linalg.inv(gTv)
    world2lidar = np.linalg.inv(vTl) @ world2ego

    sensor_infos = {
        'LIDAR_TOP': {
            'lidar2ego':   vTl.copy(),
            'world2lidar': world2lidar,
        }
    }

    for real_cam, cam_key in REAL_CAM_TO_PLANNING_KEY.items():
        if real_cam not in calib['cameras']:
            continue
        cam_c = calib['cameras'][real_cam]

        cTv      = cam_c['cTv']                  # vehicle → camera
        cam2ego  = np.linalg.inv(cTv)            # camera → vehicle
        world2cam = cTv @ world2ego               # world → vehicle → camera

        # Relative image path from DATA_ROOT (used by the dataloader with data_root=DATA_ROOT)
        ts_entry = timesync.get(real_cam, [('', '')] * (frame_idx + 1))[frame_idx]
        img_filename = (str(ts_entry[0]) + ts_entry[1]) if ts_entry and ts_entry[0] else ''
        data_path = os.path.join(split, seq_rel_path, real_cam, img_filename)

        sensor_infos[cam_key] = {
            'cam2ego':   cam2ego,
            'intrinsic': cam_c['K_undistortion'].copy(),
            'world2cam': world2cam,
            'data_path': data_path,
        }

    return sensor_infos


def _theil_sen(t, x):
    """Median of pairwise slopes; robust to single-frame position outliers."""
    n = len(t)
    slopes = [(x[j] - x[i]) / (t[j] - t[i])
              for i in range(n) for j in range(i + 1, n) if t[j] > t[i]]
    return np.median(slopes, axis=0) if slopes else np.zeros(x.shape[1:])


def build_track_kinematics(labels_tswise, timestamps, gTv_list, vTl):
    """
    Pre-pass over a whole sequence: clean tracks and estimate velocities.

    Returns:
        info : dict {(frame_i, orig_track_id): (new_track_id, vel_world_xy)}
        stats: dict with counters (splits per class, objects w/o velocity)
    """
    tracks = {}   # orig_id -> list of (frame_i, t_sec, pos_world(3), cls)
    for i, ts in enumerate(timestamps):
        if ts not in labels_tswise:
            continue
        lidar2world = gTv_list[i] @ vTl
        for obj in labels_tswise[ts]:
            try:
                coarse = NUSCENES_TO_COARSE.get(get_nuscenes_object_types(obj))
            except (ValueError, KeyError):
                continue
            if coarse is None:
                continue
            pos_lidar = np.asarray(obj['position'], dtype=np.float64)
            if np.linalg.norm(pos_lidar[:2]) > MAX_DISTANCE:
                continue
            pos_world = (lidar2world @ np.append(pos_lidar, 1.0))[:3]
            tracks.setdefault(obj['track_id'], []).append((i, ts / 1e9, pos_world, coarse))

    info, splits, no_vel = {}, {}, 0
    for tid, samples in tracks.items():
        samples.sort(key=lambda r: r[0])
        # split at physically impossible jumps
        seg, segs = 0, [[]]
        for k, (i, t, pw, cls) in enumerate(samples):
            if k > 0:
                _, t0, p0, _ = samples[k - 1]
                if t > t0 and np.linalg.norm(pw[:2] - p0[:2]) / (t - t0) > MAX_SPEED.get(cls, 70.0):
                    seg += 1
                    segs.append([])
                    splits[cls] = splits.get(cls, 0) + 1
            segs[seg].append((i, t, pw))
        # robust velocity per segment
        for seg_idx, sg in enumerate(segs):
            new_id = tid + seg_idx * SPLIT_ID_STRIDE
            t_arr = np.array([r[1] for r in sg])
            p_arr = np.stack([r[2][:2] for r in sg])
            for k, (i, t, pw) in enumerate(sg):
                lo, hi = max(0, k - VEL_HALF_WINDOW), min(len(sg), k + VEL_HALF_WINDOW + 1)
                if hi - lo >= 2:
                    v = _theil_sen(t_arr[lo:hi], p_arr[lo:hi])
                else:
                    v = np.zeros(2)
                    no_vel += 1
                info[(i, tid)] = (new_id, v)
    return info, dict(splits=splits, no_vel=no_vel, n_obj=len(info))


def process_annotations(labels_tswise, timestamp_ns, frame_i, kin, gTv, vTl):
    """
    Convert one timestamp's annotations into gt_boxes and associated arrays.

    Annotation geometry (from annotations.json after conversion to timestamp-wise):
        obj['position']    — [cx, cy, cz] in LiDAR frame
        obj['dimension']   — [l, w, h]
        obj['orientation'] — scalar yaw (rad), raw arctan2 in LiDAR frame

    kin: output of build_track_kinematics (cleaned ids + robust world velocity).

    Returns:
        gt_boxes       : list[ndarray(9,)]   [cx,cy,cz, l,w,h, yaw, vx,vy]
        gt_names       : list[str]
        gt_ids         : list[int]
        npc2world_list : list[ndarray(4,4)]  object pose in world frame
    """
    gt_boxes, gt_names, gt_ids, npc2world_list = [], [], [], []

    if timestamp_ns not in labels_tswise:
        return gt_boxes, gt_names, gt_ids, npc2world_list

    lidar2world = gTv @ vTl    # LiDAR → vehicle → world (ENU)
    R_w2l = np.linalg.inv(lidar2world)[:3, :3]

    for obj in labels_tswise[timestamp_ns]:
        try:
            nuscenes_cls = get_nuscenes_object_types(obj)
        except (ValueError, KeyError):
            continue
        coarse_cls = NUSCENES_TO_COARSE.get(nuscenes_cls)
        if coarse_cls is None:
            continue

        pos_lidar = np.asarray(obj['position'],  dtype=np.float64)   # [cx, cy, cz]
        dims      = np.asarray(obj['dimension'], dtype=np.float64)   # [l,  w,  h ]
        yaw       = float(obj['orientation'])                         # rad, LiDAR frame

        if np.linalg.norm(pos_lidar[:2]) > MAX_DISTANCE:
            continue

        track_id = obj['track_id']
        new_id, vel_xy = kin[(frame_i, track_id)]
        vel_lidar = R_w2l @ np.array([vel_xy[0], vel_xy[1], 0.0])
        vx, vy = float(vel_lidar[0]), float(vel_lidar[1])

        # npc2world: object pose matrix in world frame
        obj_pose_lidar          = np.eye(4)
        obj_pose_lidar[:3, :3]  = Rotation.from_euler('z', yaw).as_matrix()
        obj_pose_lidar[:3,  3]  = pos_lidar
        npc2world               = lidar2world @ obj_pose_lidar

        box = np.array([
            pos_lidar[0], pos_lidar[1], pos_lidar[2],
            dims[0], dims[1], dims[2],
            yaw,
            vx, vy,
        ], dtype=np.float32)

        gt_boxes.append(box)
        gt_names.append(coarse_cls)
        gt_ids.append(int(new_id))
        npc2world_list.append(npc2world.astype(np.float64))

    return gt_boxes, gt_names, gt_ids, npc2world_list


# ═══════════════════════════════════════════════════════════════════════════════
# Main per-worker processing
# ═══════════════════════════════════════════════════════════════════════════════

def repair_missing_images(frames):
    """
    Some frames have an empty camera path because that camera's timesync row was empty
    (sensor sync gap). Borrow the nearest same-sequence frame's file for that camera so the
    pkl never contains an unreadable path. Frames are kept (not dropped) so that fixed
    frame-offset lookups in the dataloaders stay aligned.
    """
    def ok(path):
        return path.lower().endswith(('.jpg', '.jpeg', '.png'))

    n_fixed = 0
    for pos, fr in enumerate(frames):
        for cam, sensor in fr['sensors'].items():
            if 'CAM' not in cam or ok(sensor['data_path']):
                continue
            for off in range(1, len(frames)):
                cands = [q for q in (pos - off, pos + off) if 0 <= q < len(frames)]
                src = next((frames[q]['sensors'][cam]['data_path'] for q in cands
                            if ok(frames[q]['sensors'][cam]['data_path'])), None)
                if src is not None:
                    sensor['data_path'] = src
                    n_fixed += 1
                    break
    return n_fixed


def load_full_recording(full_dir):
    """
    The un-split recording the train/val/test chunks were cut from. Only used to look
    *outside* a chunk (ego pose + annotations of the frames before/after it); never as samples.
    """
    ts_file  = os.path.join(full_dir, 'timesync_info.csv')
    timesync = read_timesync_file(ts_file)
    with open(os.path.join(full_dir, 'annotations.json'), 'r') as f:
        labels = convert_labels_from_tracks_wise_to_timestamp_wise(json.load(f))
    ts = timesync['timestamp_nanoseconds']
    return dict(dir=full_dir, ts=ts, vs=timesync['vehicle_state'], labels=labels,
                index={t: i for i, t in enumerate(ts)})


def lidar_only_sensor_info(vTl, gTv):
    return {'LIDAR_TOP': {'lidar2ego': vTl.copy(),
                          'world2lidar': np.linalg.inv(vTl) @ np.linalg.inv(gTv)}}


def preprocess(seq_list, worker_idx, tmp_dir, split, data_root, out_dir,
               full_dir=None, ext_past=0, ext_future=0):
    """
    Worker function: iterate over a list of sequence chunks, build frame dicts,
    and write a temporary pkl file for this worker.

    With `full_dir`, every chunk additionally gets `ext_past` / `ext_future` GT-only
    "extension" frames (ego pose + annotated objects, no images) read from the un-split
    recording. They are expressed in the chunk's own ENU origin and share the chunk's cleaned
    track ids, so dataloaders can look past the chunk boundary for future / past trajectories.
    """
    final_data = []
    ext_data   = {}     # folder -> {'pre': [nearest first], 'post': [in time order]}
    iterable   = tqdm(seq_list, desc=f'Worker {worker_idx}') if worker_idx == 0 else seq_list
    full = load_full_recording(full_dir) if (full_dir and (ext_past or ext_future)) else None

    for seq_rel_path in iterable:
        seq_path = os.path.join(data_root, split, seq_rel_path)

        # ── Calibration ──────────────────────────────────────────────────────
        calib_file = os.path.join(seq_path, 'calibration.json')
        if not os.path.exists(calib_file):
            print(f'[WARN] skip {seq_rel_path}: calibration.json missing')
            continue
        calib       = load_calibration_file(calib_file)
        vTl         = calib['lidars']['middle_lidar']['vTl']      # LiDAR → vehicle
        vTa         = calib['adma']['vTa']                        # ADMA  → vehicle
        vehicle_dim = np.asarray(calib['vehicle']['dimension'])   # [l, w, h]

        # ── Timesync ─────────────────────────────────────────────────────────
        ts_file = os.path.join(seq_path, 'timesync_info.csv')
        if not os.path.exists(ts_file):
            print(f'[WARN] skip {seq_rel_path}: timesync_info.csv missing')
            continue
        timesync   = read_timesync_file(ts_file)
        timestamps = timesync['timestamp_nanoseconds']
        if not timestamps:
            continue
        n_real = len(timestamps)

        # ── Annotations ──────────────────────────────────────────────────────
        ann_file = os.path.join(seq_path, 'annotations.json')
        if not os.path.exists(ann_file):
            print(f'[WARN] skip {seq_rel_path}: annotations.json missing')
            continue
        with open(ann_file, 'r') as f:
            labels_trackwise = json.load(f)
        labels_tswise = convert_labels_from_tracks_wise_to_timestamp_wise(labels_trackwise)

        # ── Locate the chunk inside the un-split recording ───────────────────
        pre_gi, post_gi = [], []
        if full is not None:
            g0 = full['index'].get(timestamps[0])
            if g0 is None or full['ts'][g0:g0 + n_real] != timestamps:
                print(f'[WARN] {seq_rel_path}: chunk is not a contiguous slice of {full_dir}; no extension')
            else:
                pre_gi  = list(range(max(0, g0 - ext_past), g0))
                post_gi = list(range(g0 + n_real, min(len(full['ts']), g0 + n_real + ext_future)))
        n_pre = len(pre_gi)
        # extended timeline = pre + chunk + post
        ts_all = [full['ts'][g] for g in pre_gi] + list(timestamps) + [full['ts'][g] for g in post_gi]
        if pre_gi or post_gi:
            labels_all = dict(labels_tswise)
            for g in pre_gi + post_gi:
                if full['ts'][g] in full['labels']:
                    labels_all[full['ts'][g]] = full['labels'][full['ts'][g]]
        else:
            labels_all = labels_tswise

        # ── ENU origin from first ADMA frame of this sequence ────────────────
        first_vs   = timesync['vehicle_state'][0]
        first_adma = load_adma_file_data(
            os.path.join(seq_path, 'vehicle_state', str(first_vs[0]) + first_vs[1]))
        origin_lat = first_adma['ins_lat_abs']
        origin_lon = first_adma['ins_long_abs']
        origin_alt = first_adma['ins_height_msl']

        # ── Pre-compute gTv for every frame of the extended timeline ─────────
        def gtv_from(adma_path):
            return calculate_gTv(load_adma_file_data(adma_path), vTa, origin_lat, origin_lon, origin_alt)

        gTv_all = []
        for g in pre_gi:
            vs_entry = full['vs'][g]
            gTv_all.append(gtv_from(os.path.join(full['dir'], 'vehicle_state', str(vs_entry[0]) + vs_entry[1])))
        for i in range(n_real):
            vs_entry = timesync['vehicle_state'][i]
            gTv_all.append(gtv_from(os.path.join(seq_path, 'vehicle_state', str(vs_entry[0]) + vs_entry[1])))
        for g in post_gi:
            vs_entry = full['vs'][g]
            gTv_all.append(gtv_from(os.path.join(full['dir'], 'vehicle_state', str(vs_entry[0]) + vs_entry[1])))

        vel_arr, accel_arr, rot_rate_arr = compute_temporal_kinematics(gTv_all, ts_all)

        # ── Track cleaning + velocities over the whole extended timeline ─────
        seq_start = len(final_data)
        kin, kin_stats = build_track_kinematics(labels_all, ts_all, gTv_all, vTl)
        if kin_stats['splits']:
            print(f'[INFO] {seq_rel_path}: split tracks at impossible jumps {kin_stats["splits"]}')

        def frame_common(k):
            """Fields shared by real and extension frames; k indexes the extended timeline."""
            gTv = gTv_all[k]
            gt_boxes, gt_names, gt_ids, npc2world_list = \
                process_annotations(labels_all, ts_all[k], k, kin, gTv, vTl)
            n_boxes = len(gt_boxes)
            return {
                'folder':         seq_rel_path,
                'town_name':      seq_rel_path.split('_')[0],   # date / location prefix
                'frame_idx':      k - n_pre,                    # <0 before the chunk, >=n_real after it
                'has_annotation': ts_all[k] in labels_all,      # False = frame not labelled in the raw data
                'timestamp_ns':   int(ts_all[k]),

                # ── Ego state (ENU world frame of this chunk) ─────────────
                'ego_yaw':           float(np.arctan2(gTv[1, 0], gTv[0, 0])),   # angle from East, CCW
                'ego_translation':   gTv[:3, 3].copy(),          # (3,) ENU metres
                'ego_vel':           vel_arr[k].copy(),          # (3,) vehicle frame, m/s
                'ego_accel':         accel_arr[k].copy(),        # (3,) vehicle frame, m/s²
                'ego_rotation_rate': rot_rate_arr[k].copy(),     # (3,) vehicle frame, rad/s
                'ego_size':          vehicle_dim.copy(),         # [l, w, h] metres
                'world2ego':         np.linalg.inv(gTv),         # (4,4)

                # ── Annotations: gt_boxes [cx,cy,cz, l,w,h, yaw, vx,vy] ──
                'gt_ids':    np.array(gt_ids,   dtype=np.int64),
                'gt_boxes':  np.stack(gt_boxes).astype(np.float32) if n_boxes else np.zeros((0, 9), dtype=np.float32),
                'gt_names':  np.array(gt_names, dtype=object),
                'num_points': np.full(n_boxes, -1, dtype=np.int32),
                'npc2world':  np.stack(npc2world_list).astype(np.float64) if n_boxes else np.zeros((0, 4, 4), dtype=np.float64),
            }

        for i in range(n_real):
            k = n_pre + i
            frame_data = frame_common(k)
            frame_data.update({
                # ── Driving commands (unavailable for real data) ──────────
                'brake':           0.0,
                'throttle':        0.0,
                'steer':           0.0,
                'command_near':    3,           # 3 = go straight (CARLA convention)
                'command_near_xy': np.zeros(2),
                'command_far':     3,
                'command_far_xy':  np.zeros(2),
                'action_id':       -1,
                # ── Sensor calibration & data paths ───────────────────────
                'sensors': build_sensor_infos(calib, gTv_all[k], vTl, timesync, i, seq_rel_path, split),
            })
            final_data.append(frame_data)

        n_fixed = repair_missing_images(final_data[seq_start:])
        if n_fixed:
            print(f'[INFO] {seq_rel_path}: repaired {n_fixed} missing camera path(s)')

        if pre_gi or post_gi:
            def ext_frame(k):
                fr = frame_common(k)
                fr['is_extension'] = True
                fr['sensors'] = lidar_only_sensor_info(vTl, gTv_all[k])
                return fr
            ext_data[seq_rel_path] = {
                'pre':  [ext_frame(n_pre - 1 - j) for j in range(n_pre)],                   # nearest first
                'post': [ext_frame(n_pre + n_real + j) for j in range(len(post_gi))],       # time order
            }

    tmp_path = os.path.join(out_dir, tmp_dir,
                            f'working-planing_infos_{split}_{worker_idx}.pkl')
    os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
    with open(tmp_path, 'wb') as f:
        pickle.dump({'infos': final_data, 'ext_infos': ext_data}, f)
    print(f'Worker {worker_idx}: {len(final_data)} frames, {len(ext_data)} extended chunks → {tmp_path}')


def generate_infos(seq_list, workers, split, tmp_dir, data_root, out_dir,
                   full_dir=None, ext_past=0, ext_future=0):
    """
    Distribute seq_list across `workers` processes, then merge their outputs
    into a single working-planing_infos_{split}.pkl.
    """
    n    = len(seq_list)
    cuts = [(n // workers) * i for i in range(workers)] + [n]

    launched = []
    for i in range(workers):
        sub = seq_list[cuts[i]:cuts[i + 1]]
        if not sub:
            continue
        p = multiprocessing.Process(target=preprocess,
                                    args=(sub, i, tmp_dir, split, data_root, out_dir, full_dir, ext_past, ext_future))
        p.start()
        launched.append((i, p))

    for _, p in launched:
        p.join()

    union_data, union_ext = [], {}
    for i, _ in launched:
        tmp_path = os.path.join(out_dir, tmp_dir,
                                f'working-planing_infos_{split}_{i}.pkl')
        if os.path.exists(tmp_path):
            with open(tmp_path, 'rb') as f:
                part = pickle.load(f)
            union_data.extend(part['infos'])
            union_ext.update(part['ext_infos'])
        else:
            print(f'[WARN] missing temp file: {tmp_path}')

    out_path = os.path.join(out_dir, f'working-planing_infos_{split}.pkl')
    if full_dir and (ext_past or ext_future):
        # dict format: real frames + GT-only context frames around every chunk (see preprocess)
        out = {'infos': union_data, 'ext_infos': union_ext,
               'meta': {'ext_past': ext_past, 'ext_future': ext_future, 'full_sequence_dir': full_dir}}
    else:
        out = union_data      # plain list format (no context frames)
    with open(out_path, 'wb') as f:
        pickle.dump(out, f)
    print(f'Saved {len(union_data)} frames ({len(union_ext)} chunks with extension) → {out_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        '--dataset_root', required=True,
        help='Root folder containing train/ and val/ sequence-chunk subdirs '
             '(the root_folder used by create_nuscenes_format.py)')
    ap.add_argument(
        '--split_json', required=True,
        help='JSON file with {"train": [chunk_names], "val": [chunk_names]}. '
             'Produced by create_sequences_from_annotation_file.py.')
    ap.add_argument(
        '--out_dir', required=True,
        help='Output directory for working-planing_infos_{train,val}.pkl')
    ap.add_argument(
        '--workers', type=int, default=8,
        help='Number of parallel worker processes (default: 8)')
    ap.add_argument(
        '--full_sequence_dir', default=None,
        help='Un-split recording the chunks were cut from (e.g. .../rosbags_converted/day). If given, '
             'every chunk is stored with GT-only extension frames from before / after it.')
    ap.add_argument('--ext_past', type=int, default=24,
                    help='extension frames before each chunk (>= past_steps * sample_interval)')
    ap.add_argument('--ext_future', type=int, default=64,
                    help='extension frames after each chunk (>= predict_steps * sample_interval)')
    ap.add_argument('--ext_splits', nargs='+', default=['train', 'val'],
                    help='splits that get extension frames (the dataloader decides which it uses)')
    ap.add_argument(
        '--tmp_dir', default='tmp_data',
        help='Sub-directory name under out_dir for temporary per-worker pkl files')
    args = ap.parse_args()

    data_root = args.dataset_root
    out_dir   = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    with open(args.split_json, 'r') as f:
        split_data = json.load(f)

    def ext_args(split):
        if args.full_sequence_dir and split in args.ext_splits:
            return args.full_sequence_dir, args.ext_past, args.ext_future
        return None, 0, 0

    train_seqs = split_data.get('train', [])
    val_seqs   = split_data.get('val',   [])
    print(f'Sequences: {len(train_seqs)} train / {len(val_seqs)} val')

    if train_seqs:
        print('Processing train...')
        generate_infos(train_seqs, args.workers, 'train', args.tmp_dir, data_root, out_dir,
                       *ext_args('train'))

    if val_seqs:
        print('Processing val...')
        generate_infos(val_seqs, args.workers, 'val', args.tmp_dir, data_root, out_dir,
                       *ext_args('val'))

    print('Done.')
