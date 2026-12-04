# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import csv
import gzip
import json
import uuid
import time
import logging
import numpy as np
import cv2
import laspy
import pandas as pd
from copy import deepcopy
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from scipy.spatial.transform import Rotation
from pyproj import Geod
from pqdm.processes import pqdm
from name_mapping import NameMapping

# ─── Constants ────────────────────────────────────────────────────────────────

ego2lidar = np.array([
    [0.0013955, -0.9999983, -0.0012190,  0.0   ],
    [0.9999865,  0.0013894,  0.0050018,  0.49  ],
    [-0.0050001, -0.0012259,  0.9999868, -2.0565],
    [0.0,        0.0,        0.0,         1.0  ]])

ue2righthead = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)

TIMESYNC_COLUMNS = [
    'timestamp_nanoseconds', 'middle_lidar',
    'front_right_camera', 'front_left_camera', 'left_camera',
    'back_left_camera', 'back_right_camera', 'right_camera',
]

FOLDER_NAME_MAP = {
    'rgb_left':        'left_camera',
    'rgb_front_left':  'front_left_camera',
    'rgb_front_right': 'front_right_camera',
    'rgb_right':       'right_camera',
    'rgb_back_left':   'back_left_camera',
    'rgb_back_right':  'back_right_camera',
}

NUSCENES_2_OBJ_CATEGORIES = {
    "bicycle": "Cyclist", "car": "Car", "van": "Van", "truck": "Truck",
    "bus": "Bus", "traffic_cone": "Other", "traffic_sign": "Other",
    "motorcycle": "Motorcycle", "pedestrian": "Pedestrian", "others": "Other",
}

CAMERA_TO_FOLDER_MAP = {
    'CAM_LEFT':        'left_camera',
    'CAM_FRONT_LEFT':  'front_left_camera',
    'CAM_FRONT_RIGHT': 'front_right_camera',
    'CAM_RIGHT':       'right_camera',
    'CAM_BACK_LEFT':   'back_left_camera',
    'CAM_BACK_RIGHT':  'back_right_camera',
}

CARLA_CHILD_ID = {9, 10, 11, 12, 13, 14, 48, 49}
CARLA_CLS_EMERGENCY = {
    "vehicle.ford.ambulance", "vehicle.carlamotors.firetruck",
    "vehicle.dodge.charger_police_2020", "vehicle.dodge.charger_police",
}
CARLA_CLS2ATTR = {
    "Bus":        {"6": "rigid"},
    "Truck":      {"2": "regular"},
    "Car":        {"2": "regular"},
    "Van":        {"2": "regular"},
    "Motorcycle": {"5": "r"},
    "Cyclist":    {"5": "r"},
}

_ATTR_OPTIONS = {
    1: ['adult', 'child'],
    2: ['emergency', 'regular', 'public_transport'],
    3: ['car_trailer', 'truck_trailer', 'cyclist_trailer'],
    4: ['s', 'w', 'si'],
    5: ['s', 'r', 'p'],
    6: ['bendy', 'rigid'],
}

MIN_LIDAR_POINTS_THRESHOLD = 5
PROJ_LIDAR2EGO = False
WINDOW_HEIGHT = 900
WINDOW_WIDTH = 1600


def point_in_canvas_hw(pos):
    return (0 <= pos[0] < WINDOW_HEIGHT) and (0 <= pos[1] < WINDOW_WIDTH)


def point_is_occluded(point, vertex_depth, depth_map):
    from itertools import product
    y, x = map(int, point)
    neighbours = product((1, -1), repeat=2)
    is_occluded = []
    for dy, dx in neighbours:
        if point_in_canvas_hw((y + dy, x + dx)):
            is_occluded.append(depth_map[y + dy, x + dx] < vertex_depth)
    return all(is_occluded)


def calculate_occlusion_stats(bbox_points, depth, depth_map, max_render_depth):
    num_visible_vertices = 0
    num_invisible_vertices = 0
    num_vertices_outside_camera = 0
    points = []
    for i in range(len(bbox_points)):
        x_2d, y_2d = bbox_points[i][0], bbox_points[i][1]
        point_depth = depth[i]
        if max_render_depth > point_depth > 0 and point_in_canvas_hw((y_2d, x_2d)):
            if point_is_occluded((y_2d, x_2d), point_depth, depth_map):
                num_invisible_vertices += 1
                vertex_color = (0, 0, 255)
            else:
                num_visible_vertices += 1
                vertex_color = (0, 255, 0)
            points.append((x_2d, y_2d, vertex_color))
        else:
            num_vertices_outside_camera += 1
    return num_visible_vertices, num_invisible_vertices, num_vertices_outside_camera, points


def calculate_cube_vertices(center, extent):
    cx, cy, cz = center
    x, y, z = extent
    return [
        (cx + x, cy + y, cz + z), (cx + x, cy + y, cz - z),
        (cx + x, cy - y, cz + z), (cx + x, cy - y, cz - z),
        (cx - x, cy + y, cz + z), (cx - x, cy + y, cz - z),
        (cx - x, cy - y, cz + z), (cx - x, cy - y, cz - z),
    ]


# ─── Stage 1: Train/val split generation ─────────────────────────────────────

def load_data_dirs(data_dir):
    data_dirs = {}
    with os.scandir(data_dir) as it:
        for route_entry in it:
            if not route_entry.is_dir():
                continue
            scenario_dirs = set()
            with os.scandir(route_entry.path) as sit:
                for s in sit:
                    if s.is_dir():
                        scenario_dirs.add(s.path)
            data_dirs[route_entry.name] = scenario_dirs
    return data_dirs


def _load_result_json(args):
    filename, result_dir = args
    with open(os.path.join(result_dir, filename), 'r') as f:
        return filename, json.load(f)


def check_route(result_dir, data_dirs):
    json_files = [f for f in os.listdir(result_dir) if f.endswith(".json")]
    with ThreadPoolExecutor() as executor:
        loaded = list(executor.map(_load_result_json, [(f, result_dir) for f in json_files]))

    filtered = {k: set(v) for k, v in data_dirs.items()}

    for filename, data in loaded:
        file_prefix = filename[:-7]
        for route in data['_checkpoint']['records']:
            status = route['status']
            if ("TickRuntime" in status or "Simulation crashed" in status) and "deviated " not in status:
                town = route.get('town_name', 'unknown')
                print(f"{route['save_name']} [{town}] - {status}")
                data_prefix = f"{filename[:-5]}_expert_traj_route{route['index']}"
                if file_prefix not in filtered:
                    continue
                to_remove = {rd for rd in filtered[file_prefix]
                             if os.path.basename(rd).startswith(data_prefix + "_")}
                filtered[file_prefix] -= to_remove

    return filtered


def generate_train_val_split(data_dirs, save_path, val_map):
    json_dict = {'train': [], 'val': []}
    for dir_name, scenarios in data_dirs.items():
        key = 'val' if val_map.lower() in dir_name.lower() else 'train'
        for scenario_dir in sorted(scenarios):
            json_dict[key].append(scenario_dir)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(json_dict, f, indent=4)

# ─── Stage 2: CARLA → intermediate format ────────────────────────────────────

def invert_pose(pose):
    inv = np.eye(4)
    inv[:3, :3] = pose[:3, :3].T
    inv[:3, -1] = -inv[:3, :3] @ pose[:3, -1]
    return inv


def compute_obb_location_and_yaw_ordered(vertices):
    location = np.mean(vertices, axis=0)
    x_vec = np.mean(vertices[0:4], axis=0) - np.mean(vertices[4:8], axis=0)
    return location, np.arctan2(x_vec[1], x_vec[0])


def name2cls_attr(carla_name):
    if "walker" in carla_name:
        cls_id = int(carla_name.split(".")[-1])
        attr = {"1": "child", "4": "w"} if cls_id in CARLA_CHILD_ID else {"1": "adult", "4": "w"}
        return "Pedestrian", attr
    if carla_name in NameMapping:
        obj_cls = NUSCENES_2_OBJ_CATEGORIES[NameMapping[carla_name]]
        if carla_name in CARLA_CLS_EMERGENCY:
            return obj_cls, {"2": "emergency"}
        return obj_cls, CARLA_CLS2ATTR.get(obj_cls, {})
    return "Other", {}


def get_calib_json(anno_dir, save_path):
    anno_files = sorted(os.listdir(anno_dir))
    with gzip.open(os.path.join(anno_dir, anno_files[0]), 'rt', encoding='utf-8') as f:
        data = json.load(f)

    vTl = np.linalg.inv(ego2lidar).tolist() if not PROJ_LIDAR2EGO else np.eye(4).tolist()
    calibration = {
        "middle_lidar": {"extrinsics": {"vTl": vTl}},
        "adma": {"extrinsics": {"vTa": [
            [1.0, 0.0, 0.0, -0.303908],
            [0.0, 1.0, 0.0,  0.026288],
            [0.0, 0.0, 1.0, -0.28586 ],
            [0.0, 0.0, 0.0,  1.0     ]]}},
        "state": {"dimension": (np.array(data["bounding_boxes"][0]["extent"]) * 2).tolist()},
    }

    for sensor_name, params in data["sensors"].items():
        if "CAM" not in sensor_name:
            continue
        intrinsic = np.array(params["intrinsic"]).T
        ego2cam = ue2righthead @ invert_pose(np.array(params["cam2ego"]))
        cam_param = deepcopy({
            "intrinsics": {
                "RadialDistortion": [-1, 0, 0],
                "TangentialDistortion": [0, 0],
                "ImageSize": [1080, 1920],
                "IntrinsicMatrix": intrinsic.tolist(),
            },
            "extrinsics": {"cTv": ego2cam.tolist()},
        })
        calibration[CAMERA_TO_FOLDER_MAP[sensor_name]] = cam_param

    with open(f"{save_path}/calibration.json", 'w') as f:
        json.dump(calibration, f, indent=4)


def create_timesync_file(work_dir, save_path, downsample_step=1):
    lidar_files = sorted(os.listdir(f"{work_dir}/lidar"))
    pd_dict = {}
    for i in range(1, len(lidar_files), downsample_step):  # skip frame 0: empty annotations at route start
        curr_ts = int((i / 20) * 1e9)
        idx = i // downsample_step
        frame_name = Path(lidar_files[i]).stem
        pd_dict[idx] = [curr_ts, f"{curr_ts}.npz"] + [f"{frame_name}.jpg"] * 6
    df = pd.DataFrame.from_dict(pd_dict, orient='index', columns=TIMESYNC_COLUMNS).transpose()
    df.to_csv(f"{save_path}/timesync_info.csv")


def preprocess_anno(anno_dir, downsample_step=1):
    anno_files = sorted(os.listdir(anno_dir))
    actor_tracks = {}
    for i in range(1, len(anno_files), downsample_step):  # skip frame 0: empty annotations at route start
        with gzip.open(os.path.join(anno_dir, anno_files[i]), 'rt', encoding='utf-8') as f:
            data = json.load(f)
        world2ego = data["bounding_boxes"][0]["world2ego"]
        curr_ts = int((i / 20) * 1e9)

        for bbox in data["bounding_boxes"]:
            if bbox["class"] == "ego_vehicle" or "world_cord" not in bbox:
                continue
            if "num_points" in bbox and bbox["num_points"] < MIN_LIDAR_POINTS_THRESHOLD:
                continue
            elif "num_points" not in bbox and bbox["distance"] > 30:
                continue

            vertices = np.array(bbox["world_cord"])
            verts_h = np.hstack((vertices, np.ones((len(vertices), 1))))
            pt_ego = world2ego @ verts_h.T
            if not PROJ_LIDAR2EGO:
                pt_frame = (ego2lidar @ pt_ego).T
            else:
                pt_frame = pt_ego.T
            center, yaw = compute_obb_location_and_yaw_ordered(pt_frame)

            if "num_points" not in bbox and np.linalg.norm(center[:3]) > 30:
                continue

            track_id = int(bbox["id"])
            obj_cls, obj_attr = name2cls_attr(bbox["type_id"])
            center_r = np.round(center, 3)[:3].tolist()
            extend_r = np.round(np.array(bbox["extent"]) * 2, 3).tolist()
            yaw_r = float(np.round(yaw, 3))

            if track_id not in actor_tracks:
                actor_tracks[track_id] = {
                    "track_id":    track_id,
                    "object_type": obj_cls,
                    "dimensions":  [extend_r],
                    "timestamps":  [curr_ts],
                    "positions":   [center_r],
                    "orientations": [yaw_r],
                    "attributes":  obj_attr,
                }
            else:
                t = actor_tracks[track_id]
                t["timestamps"].append(curr_ts)
                t["positions"].append(center_r)
                t["orientations"].append(yaw_r)
    return actor_tracks


def preprocess_lidar(work_dir, save_dir, downsample_step=1):
    lidar_files = sorted(os.listdir(f"{work_dir}/lidar"))
    anno_files = sorted(os.listdir(f"{work_dir}/anno"))
    save_path = f"{save_dir}/middle_lidar"
    os.makedirs(save_path, exist_ok=True)
    lidar2ego = np.linalg.inv(ego2lidar)
    for i in range(1, len(lidar_files), downsample_step):  # skip frame 0: empty annotations at route start
        curr_ts = int((i / 20) * 1e9)
        las = laspy.read(os.path.join(work_dir, "lidar", lidar_files[i]))
        points = np.vstack((las.x, las.y, las.z)).T
        if not PROJ_LIDAR2EGO:
            pts_h = np.hstack((points, np.ones((len(points), 1))))
            new_pt = (ego2lidar @ pts_h.T).T
        else:
            new_pt = points

        # Remove ego vehicle LiDAR returns using the OBB from the annotation
        with gzip.open(os.path.join(work_dir, "anno", anno_files[i]), "rt") as f:
            anno = json.load(f)
        ego_bbox = anno["bounding_boxes"][0]
        world_cord = np.array(ego_bbox["world_cord"])       # (8, 3)
        world2ego_mat = np.array(ego_bbox["world2ego"])     # (4, 4)
        extent = np.array(ego_bbox["extent"])               # (3,) half-extents

        center_world = world_cord.mean(axis=0)
        center_ego = (world2ego_mat @ np.append(center_world, 1.0))[:3]

        pts_xyz = new_pt[:, :3]
        pts_lidar_h = np.hstack((pts_xyz, np.ones((len(pts_xyz), 1))))
        pts_ego = (lidar2ego @ pts_lidar_h.T).T[:, :3]

        delta = pts_ego - center_ego
        inside = ((np.abs(delta[:, 0]) < extent[0]) &
                  (np.abs(delta[:, 1]) < extent[1]) &
                  (np.abs(delta[:, 2]) < extent[2]))
        new_pt = new_pt[~inside]

        np.savez_compressed(
            f"{save_path}/{curr_ts}.npz",
            x=new_pt[:, 0], y=new_pt[:, 1], z=new_pt[:, 2],
            intensity=np.ones(len(new_pt), dtype=np.float32),
            timestamp=np.full(len(new_pt), curr_ts, dtype=np.float64),
        )


def create_symlink(work_dir, save_path):
    for src_name, tar_name in FOLDER_NAME_MAP.items():
        src = os.path.join(work_dir, "camera", src_name)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(save_path, tar_name)
        try:
            os.symlink(src, dst)
        except FileExistsError:
            print(f"{dst} already exists")


def process_scene(scene, base_work_dir, base_save_path, downsample_step=1):
    try:
        curr_dir = os.path.join(base_work_dir, scene[0], scene[1])
        anno_dir = os.path.join(curr_dir, "anno")
        curr_save_path = os.path.join(base_save_path, scene[1])

        os.makedirs(curr_save_path, exist_ok=True)
        if os.path.exists(os.path.join(curr_save_path, f"{scene[1]}.json")):
            return f"[SUCCESS] Scene already processed: {scene[1]}"

        get_calib_json(anno_dir, curr_save_path)
        create_symlink(curr_dir, curr_save_path)
        create_timesync_file(curr_dir, curr_save_path, downsample_step)
        preprocess_lidar(curr_dir, curr_save_path, downsample_step)

        actor_tracks = preprocess_anno(anno_dir, downsample_step)
        new_anno = {"id": scene[1], "timestamp": 0.0, "tracks": list(actor_tracks.values())}
        with open(os.path.join(curr_save_path, f"{scene[1]}.json"), "w") as f:
            json.dump(new_anno, f, indent=4)

        return f"[SUCCESS] Processed scene: {scene[1]}"
    except Exception as e:
        logging.error(f"Error processing scene {scene[1]}: {e}", exc_info=True)
        return f"[ERROR] Failed to process scene: {scene[1]} - {e}"

# ─── Standalone dataset utilities (no rospy dependency) ──────────────────────

def read_timesync_file(csv_path):
    with open(csv_path, newline='') as f:
        rows = list(csv.reader(f))

    keys = [row[0] for row in rows[1:]]
    sync_data = {k: [] for k in keys}

    for col_idx in range(1, len(rows[0])):
        for row_idx, key in enumerate(keys, start=1):
            val = rows[row_idx][col_idx]
            if key == 'timestamp_nanoseconds':
                sync_data[key].append(int(val) if val else None)
            else:
                if not val:
                    sync_data[key].append(('', ''))
                else:
                    p = Path(val)
                    sync_data[key].append((p.stem, p.suffix))
    return sync_data


def read_extended_point_cloud_format_npz(input_path):
    d = np.load(input_path)
    return np.stack([d['x'], d['y'], d['z'], d['intensity'], d['timestamp']], axis=-1)


def _get_pinhole_intrinsics(camera_params):
    K = np.asarray(camera_params['IntrinsicMatrix']).reshape(3, 3).T
    D = np.insert(np.asarray(camera_params['RadialDistortion']), 2,
                  np.asarray(camera_params['TangentialDistortion']))
    image_size = tuple(np.flip(camera_params['ImageSize']))
    K_undist = cv2.getOptimalNewCameraMatrix(K, D, image_size, alpha=0)[0]
    return K, D, K_undist


def load_calibration_file(file_path):
    with open(file_path, 'r') as f:
        calibration = json.load(f)

    data = {'cameras': {}, 'lidars': {}, 'vehicle': {}, 'adma': {}}
    for key, value in calibration.items():
        if '_camera' in key:
            intr = value.get('intrinsics', {})
            extr = value.get('extrinsics', {})
            if not intr or not extr:
                continue
            K, D, K_undist = _get_pinhole_intrinsics(intr)
            data['cameras'][key] = {
                'K': K, 'D': D, 'K_undistortion': K_undist,
                'cTv': np.asarray(extr['cTv']),
            }
        elif '_lidar' in key:
            extr = value.get('extrinsics', {})
            if extr:
                data['lidars'][key] = {'vTl': np.asarray(extr['vTl'])}
        elif key == 'state':
            dim = value.get('dimension')
            if dim is not None:
                data['vehicle']['dimension'] = np.array(dim)
        elif key == 'adma':
            extr = value.get('extrinsics', {})
            if extr:
                data['adma'] = {'vTa': np.asarray(extr['vTa'])}
    return data


def convert_labels_from_tracks_wise_to_timestamp_wise(labels, skip_tracks=None):
    if labels is None:
        return None
    skip_tracks = set(skip_tracks or [])
    labels_new = {}
    for track in labels['tracks']:
        if track['track_id'] in skip_tracks:
            continue
        for ts_idx, ts in enumerate(track['timestamps']):
            if ts not in labels_new:
                labels_new[ts] = []
            entry = {
                'track_id':    track['track_id'],
                'object_type': track['object_type'],
                'position':    track['positions'][ts_idx],
                'orientation': track['orientations'][ts_idx],
                'dimension':   track['dimensions'][0] if len(track['dimensions']) == 1
                               else track['dimensions'][ts_idx],
                'attributes':  {},
            }
            for k, v in track['attributes'].items():
                entry['attributes'][k] = v[ts_idx] if isinstance(v, list) else v
            labels_new[ts].append(entry)
    return labels_new

# ─── Stage 3: NuScenes format helpers ────────────────────────────────────────

def create_token():
    return str(uuid.uuid4())


def rotation_matrix2nuscenes_quaternion(R):
    q = Rotation.from_matrix(R).as_quat()  # x, y, z, w
    return np.roll(q, 1)                    # w, x, y, z


def latlon_to_enu(lat, lon, alt, origin_lat, origin_lon, origin_alt):
    geod = Geod(ellps="WGS84")
    az12, _, dist = geod.inv(origin_lon, origin_lat, lon, lat)
    return np.array([dist * np.sin(np.deg2rad(az12)),
                     dist * np.cos(np.deg2rad(az12)),
                     alt - origin_alt])


def get_attribute_options_by_id(_id):
    if _id not in _ATTR_OPTIONS:
        raise ValueError(f'ID: {_id} not found for attribute options.')
    return _ATTR_OPTIONS[_id]


def get_nuscenes_object_types(track):
    t = track['object_type']
    attr = track['attributes']
    if t in ('Car', 'Van'):
        return 'vehicle.car'
    if t == 'Bus':
        return 'vehicle.bus.bendy' if attr.get('6') == 'bendy' else 'vehicle.bus.rigid'
    if t == 'Truck':
        return 'vehicle.truck'
    if t == 'OtherVehicle':
        return 'vehicle.truck'
    if t == 'Trailer':
        return 'vehicle.trailer'
    if t in ('Cyclist', 'E-Scooter'):
        return 'vehicle.bicycle'
    if t == 'Motorcycle':
        return 'vehicle.motorcycle'
    if t == 'Pedestrian':
        return 'human.pedestrian.adult' if attr.get('1') != 'child' else 'human.pedestrian.child'
    if t == 'OtherPedestrian':
        return 'human.pedestrian.adult'
    if t == 'Animal':
        return 'animal'
    if t == 'Other':
        return 'movable_object.barrier'
    raise ValueError(f'Object type {t} unknown.')


def get_nuscenes_attribute(track):
    t = track['object_type']
    attr = track['attributes']
    if t in ('Car', 'Van', 'Bus', 'Truck'):
        return f"vehicle.{attr.get('2', 'regular')}"
    if t == 'OtherVehicle':
        return 'vehicle.regular'
    if t == 'Trailer':
        return f"vehicle.{attr.get('3', 'truck_trailer')}"
    if t in ('Cyclist', 'E-Scooter'):
        return 'cycle.without_rider' if attr.get('5') == 's' else 'cycle.with_rider'
    if t == 'Motorcycle':
        return 'cycle.with_rider'
    if t == 'Pedestrian':
        _map = {'s': 'pedestrian.standing', 'w': 'pedestrian.walking', 'si': 'pedestrian.sitting_lying_down'}
        return _map.get(attr.get('4', 's'), 'pedestrian.standing')
    if t == 'OtherPedestrian':
        return 'pedestrian.walking'
    return None


def process_one_sequence(arg):
    (sensor_tokens, category_tokens, attribute_tokens, visibility_token_dict,
     root_folder, target_sample_folder, fused_lidar_topic, sequence, store_raw_data) = arg

    scene_token = create_token()
    log_token = create_token()
    seq_obj = ExtractNuscenesSequence(
        sensor_tokens, category_tokens, attribute_tokens, scene_token,
        visibility_token_dict, root_folder, target_sample_folder, sequence,
        store_raw_data=store_raw_data, fused_lidar_topic=fused_lidar_topic,
    )
    seq_sample_tokens = sorted(seq_obj.sample_tokens.items())
    return {
        "scene_token":              scene_token,
        "log_token":                log_token,
        "sequence":                 sequence,
        "seq_sample_tokens":        seq_sample_tokens,
        "sample_table":             seq_obj.sample_table,
        "sample_data_table":        seq_obj.sample_data_table,
        "ego_pose_table":           seq_obj.ego_pose_table,
        "calibrated_sensor_table":  seq_obj.calibrated_sensor_table,
        "sample_annotation_table":  seq_obj.sample_annotation_table,
        "instance_table":           seq_obj.instance_table,
    }

# ─── Stage 3: NuScenes classes ────────────────────────────────────────────────

class ExtractCustomNuscenes:
    def __init__(self, root_folder, sequences, target_nuscenes_folder,
                 version='v1.0-trainval', train_seq_names=None,
                 use_multiprocessing=False, num_workers=32):
        self.root_folder = root_folder
        self.train_seq_names = list(train_seq_names or [])
        self.val_seq_names = [s for s in sequences if s not in self.train_seq_names]
        self.target_nuscenes_folder = target_nuscenes_folder
        self.target_table_folder = os.path.join(target_nuscenes_folder, version)
        self.target_sample_folder = os.path.join(target_nuscenes_folder, 'samples')
        self.version = version
        self.use_multiprocessing = use_multiprocessing
        self.num_workers = num_workers
        self.lidar_topic = "middle_lidar"

        os.makedirs(self.target_table_folder, exist_ok=True)
        os.makedirs(self.target_sample_folder, exist_ok=True)

        (self.category_table, self.category_tokens,
         self.attribute_table, self.attribute_tokens) = self._build_category_attribute(sequences)
        self.sensor_table, self.sensor_tokens = self._build_sensor_table()

        self.scene_table = []
        self.log_table = []
        self.sample_table = []
        self.sample_data_table = []
        self.ego_pose_table = []
        self.calibrated_sensor_table = []
        self.sample_annotation_table = []
        self.instance_table = []

        self.visibility_table = [{"token": create_token(), "level": "1", "description": "Fully visible"}]
        self.visibility_token_dict = {v["level"]: v["token"] for v in self.visibility_table}

        if version == 'v1.0-trainval':
            print("Processing training sequences:")
            self._process_sequences(self.train_seq_names)
            print("Processing validation sequences:")
            self._process_sequences(self.val_seq_names)
        elif version == 'v1.0-test':
            print("Processing test sequences:")
            self._process_sequences(self.val_seq_names)
        else:
            raise ValueError(f"Invalid version '{version}'. Use 'v1.0-trainval' or 'v1.0-test'.")

        self.map_table = [{
            "category": "", "token": create_token(), "filename": "",
            "log_tokens": [log["token"] for log in self.log_table],
        }]

    def _build_sensor_table(self):
        sensor_table = []
        sensor_tokens = {}
        for cam in ['back_left_camera', 'left_camera', 'front_left_camera',
                    'front_right_camera', 'right_camera', 'back_right_camera']:
            tok = create_token()
            sensor_tokens[cam] = tok
            sensor_table.append({"token": tok, "channel": cam, "modality": "camera"})
            os.makedirs(os.path.join(self.target_sample_folder, cam), exist_ok=True)
        tok = create_token()
        sensor_tokens[self.lidar_topic] = tok
        sensor_table.append({"token": tok, "channel": self.lidar_topic, "modality": "lidar"})
        os.makedirs(os.path.join(self.target_sample_folder, self.lidar_topic), exist_ok=True)
        return sensor_table, sensor_tokens

    def _load_seq_json(self, sequence):
        path = os.path.join(self.root_folder, sequence, sequence + '.json')
        with open(path, 'r') as f:
            return json.load(f)

    def _build_category_attribute(self, sequences):
        category_table, category_tokens = [], {}
        attribute_table, attribute_tokens = [], {}

        with ThreadPoolExecutor() as ex:
            all_labels = list(ex.map(self._load_seq_json, sequences))

        for labels_tw in all_labels:
            for track in labels_tw['tracks']:
                obj_type = get_nuscenes_object_types(track)
                if obj_type not in category_tokens:
                    tok = create_token()
                    category_tokens[obj_type] = tok
                    category_table.append({"token": tok, "name": obj_type, "description": None})

            labels_tsw = convert_labels_from_tracks_wise_to_timestamp_wise(labels_tw)
            for ts_tracks in labels_tsw.values():
                for track in ts_tracks:
                    ns_attr = get_nuscenes_attribute(track)
                    if ns_attr and ns_attr not in attribute_tokens:
                        tok = create_token()
                        attribute_tokens[ns_attr] = tok
                        attribute_table.append({"token": tok, "name": ns_attr, "description": None})

        return category_table, category_tokens, attribute_table, attribute_tokens

    def _process_sequences(self, sequences):
        args_list = [(
            self.sensor_tokens, self.category_tokens, self.attribute_tokens,
            self.visibility_token_dict, self.root_folder, self.target_sample_folder,
            self.lidar_topic, seq, True,
        ) for seq in sequences]

        if self.use_multiprocessing:
            results = pqdm(args_list, process_one_sequence, n_jobs=self.num_workers,
                           desc="Processing sequences")
        else:
            results = [process_one_sequence(a) for a in args_list]

        for r in results:
            toks = r["seq_sample_tokens"]
            self.scene_table.append({
                "token": r["scene_token"], "log_token": r["log_token"],
                "nbr_samples": len(toks),
                "first_sample_token": toks[0][1], "last_sample_token": toks[-1][1],
                "name": r["sequence"], "description": "",
            })
            self.log_table.append({
                "token": r["log_token"], "logfile": "",
                "date_captured": r["sequence"].split('_')[0],
                "location": "Ingolstadt", "vehicle": "Audi Q8 e-tron",
            })
            self.sample_table             += r["sample_table"]
            self.sample_data_table        += r["sample_data_table"]
            self.ego_pose_table           += r["ego_pose_table"]
            self.calibrated_sensor_table  += r["calibrated_sensor_table"]
            self.sample_annotation_table  += r["sample_annotation_table"]
            self.instance_table           += r["instance_table"]

    def write_tables(self):
        tables = {
            "scene": self.scene_table, "sample": self.sample_table,
            "sample_data": self.sample_data_table,
            "sample_annotation": self.sample_annotation_table,
            "instance": self.instance_table, "category": self.category_table,
            "attribute": self.attribute_table, "visibility": self.visibility_table,
            "sensor": self.sensor_table, "calibrated_sensor": self.calibrated_sensor_table,
            "ego_pose": self.ego_pose_table, "log": self.log_table, "map": self.map_table,
        }
        for name, data in tables.items():
            with open(os.path.join(self.target_table_folder, f"{name}.json"), "w") as f:
                json.dump(data, f, indent=2)

    def write_split(self):
        split_path = os.path.join(self.target_table_folder, "split")
        os.makedirs(split_path, exist_ok=True)
        scene_names = [s['name'] for s in self.scene_table]
        if "test" in self.version:
            with open(os.path.join(split_path, 'test.txt'), 'w') as f:
                f.writelines(n + '\n' for n in scene_names)
        else:
            val_names = [n for n in scene_names if n not in self.train_seq_names]
            with open(os.path.join(split_path, 'train.txt'), 'w') as f:
                f.writelines(n + '\n' for n in self.train_seq_names)
            with open(os.path.join(split_path, 'val.txt'), 'w') as f:
                f.writelines(n + '\n' for n in val_names)


class ExtractNuscenesSequence:
    def __init__(self, sensor_tokens, category_tokens, attribute_tokens, scene_token,
                 visibility_tokens, root_folder, target_sample_folder, sequence,
                 store_raw_data=False, fused_lidar_topic=None):
        self.sensor_tokens       = sensor_tokens
        self.category_tokens     = category_tokens
        self.attribute_tokens    = attribute_tokens
        self.scene_token         = scene_token
        self.visibility_tokens   = visibility_tokens
        self.root_folder         = root_folder
        self.target_sample_folder = target_sample_folder
        self.sequence            = sequence
        self.store_raw_data      = store_raw_data
        self.fused_lidar_topic   = fused_lidar_topic

        self.sample_table            = []
        self.sample_data_table       = []
        self.ego_pose_table          = []
        self.calibrated_sensor_table = []
        self.sample_annotation_table = []
        self.instance_table          = []

        self._load_dataset_info()
        self._init_tokens()
        self._fill_static_tables()
        self._fill_data_tables()

    def _load_dataset_info(self):
        seq_dir = os.path.join(self.root_folder, self.sequence)
        self.calib_data   = load_calibration_file(os.path.join(seq_dir, 'calibration.json'))
        self.time_sync_df = read_timesync_file(os.path.join(seq_dir, 'timesync_info.csv'))
        with open(os.path.join(seq_dir, self.sequence + '.json'), 'r') as f:
            labels_tw = json.load(f)
        self.labels_tswise = convert_labels_from_tracks_wise_to_timestamp_wise(labels_tw, skip_tracks=[])

    def _init_tokens(self):
        self.instance_tokens         = {}
        self.sample_annotation_tokens = defaultdict(dict)
        self.calib_tokens            = defaultdict(dict)
        self.sample_tokens           = {}
        self.sample_data_tokens      = defaultdict(dict)
        self.pose_tokens             = {}
        self.track_id2category       = {}

        for ts in self.time_sync_df["timestamp_nanoseconds"]:
            for track in self.labels_tswise.get(ts, []):
                tid = track['track_id']
                self.sample_annotation_tokens[tid][ts] = create_token()
                if tid not in self.track_id2category:
                    self.track_id2category[tid] = get_nuscenes_object_types(track)

        for tid in self.track_id2category:
            self.instance_tokens[tid] = create_token()

        for ts in self.time_sync_df["timestamp_nanoseconds"]:
            self.sample_tokens[ts] = create_token()
            self.pose_tokens[ts]   = create_token()
            for sensor in self.sensor_tokens:
                self.sample_data_tokens[sensor][ts] = create_token()
                self.calib_tokens[sensor][ts]        = create_token()

    def _fill_static_tables(self):
        for tid, category in self.track_id2category.items():
            sorted_anns = sorted(self.sample_annotation_tokens[tid].items())
            self.instance_table.append({
                "token":                  self.instance_tokens[tid],
                "category_token":         self.category_tokens[category],
                "nbr_annotations":        len(sorted_anns),
                "first_annotation_token": sorted_anns[0][1],
                "last_annotation_token":  sorted_anns[-1][1],
            })

        timestamps = self.time_sync_df['timestamp_nanoseconds']
        for i, ts in enumerate(timestamps):
            prev_ts = timestamps[i-1] if i > 0 else None
            next_ts = timestamps[i+1] if i < len(timestamps) - 1 else None
            self.sample_table.append({
                "token":       self.sample_tokens[ts],
                "timestamp":   ts // 1000,
                "prev":        self.sample_tokens.get(prev_ts, '') if prev_ts is not None else '',
                "next":        self.sample_tokens.get(next_ts, '') if next_ts is not None else '',
                "scene_token": self.scene_token,
            })

    def _fill_data_tables(self):
        sensor_types = [k for k in self.time_sync_df if k != 'timestamp_nanoseconds']
        timestamps   = self.time_sync_df['timestamp_nanoseconds']
        print(f"Processing sequence {self.sequence} ({len(timestamps)} frames)")
        t0 = time.time()
        pcd = None

        for i, ts in enumerate(timestamps):
            prev_ts = timestamps[i-1] if i > 0 else None
            next_ts = timestamps[i+1] if i < len(timestamps) - 1 else None

            self.ego_pose_table.append({
                "token":       self.pose_tokens[ts],
                "timestamp":   ts // 1000,
                "translation": [0.0, 0.0, 0.0],
                "rotation":    rotation_matrix2nuscenes_quaternion(np.eye(3)).tolist(),
            })

            for sensor_type in sensor_types:
                info = self.time_sync_df[sensor_type][i]

                if sensor_type.endswith('camera'):
                    egoTs    = np.linalg.inv(self.calib_data['cameras'][sensor_type]['cTv'])
                    iTc      = self.calib_data['cameras'][sensor_type]['K_undistortion']
                    filename = os.path.join(self.target_sample_folder, sensor_type,
                                            f'{self.sequence}_{ts}.jpg')
                    fileformat = "jpg"
                    if not info or not info[0]:
                        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    else:
                        src = os.path.join(self.root_folder, self.sequence, sensor_type,
                                           str(info[0]) + str(info[1]))
                        image = cv2.imread(src)
                    if image is None:
                        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    hw = image.shape[:2]
                    if self.store_raw_data:
                        cv2.imwrite(filename, image)

                elif sensor_type.endswith('lidar'):
                    egoTs    = self.calib_data['lidars'][sensor_type]['vTl']
                    iTc      = None
                    filename = os.path.join(self.target_sample_folder, sensor_type,
                                            f'{self.sequence}_{ts}.pcd.bin')
                    fileformat = "pcd"
                    hw = None
                    src = os.path.join(self.root_folder, self.sequence, sensor_type,
                                       str(info[0]) + str(info[1]))
                    pcd = read_extended_point_cloud_format_npz(src).astype(np.float32)
                    pcd[:, 4] = 0.0  # replace timestamp with fake ring index
                    pcd.tofile(filename)
                else:
                    continue

                self.calibrated_sensor_table.append({
                    "token":             self.calib_tokens[sensor_type][ts],
                    "sensor_token":      self.sensor_tokens[sensor_type],
                    "translation":       egoTs[:-1, -1].tolist(),
                    "rotation":          egoTs[:-1, :-1].tolist(),
                    "camera_intrinsic":  iTc.tolist() if iTc is not None else [],
                })
                rel_filename = '/'.join(filename.split('/')[-3:])
                self.sample_data_table.append({
                    "token":                    self.sample_data_tokens[sensor_type][ts],
                    "sample_token":             self.sample_tokens[ts],
                    "ego_pose_token":           self.pose_tokens[ts],
                    "calibrated_sensor_token":  self.calib_tokens[sensor_type][ts],
                    "filename":                 rel_filename,
                    "fileformat":               fileformat,
                    "timestamp":                ts // 1000,
                    "is_key_frame":             True,
                    "height":                   hw[0] if hw is not None else None,
                    "width":                    hw[1] if hw is not None else None,
                    "prev": self.sample_data_tokens[sensor_type].get(prev_ts, '') if prev_ts is not None else '',
                    "next": self.sample_data_tokens[sensor_type].get(next_ts, '') if next_ts is not None else '',
                })

            if pcd is not None:
                vTl = self.calib_data['lidars']['middle_lidar']['vTl']
                self._create_ann_entries(ts, pcd, prev_ts, next_ts, vTl)

        print(f"Finished {self.sequence} in {time.time() - t0:.2f}s")

    def _create_ann_entries(self, ts, pcd_lidar, prev_ts, next_ts, vTl):
        if ts not in self.labels_tswise:
            return
        for obj in self.labels_tswise[ts]:
            pos_l  = np.array(obj['position'])
            dims   = np.array(obj['dimension'])
            R_l    = Rotation.from_euler('z', obj['orientation']).as_matrix()

            pos_v  = vTl[:3, :3] @ pos_l + vTl[:3, 3]
            R_v    = vTl[:3, :3] @ R_l
            pcd_v  = (vTl[:3, :3] @ pcd_lidar[:, :3].T).T + vTl[:3, 3]
            aligned = (R_v.T @ (pcd_v - pos_v).T).T
            mask   = np.all((aligned >= -dims / 2) & (aligned <= dims / 2), axis=1)

            quat      = rotation_matrix2nuscenes_quaternion(R_v)
            attr_name = get_nuscenes_attribute(obj)
            attr_toks = [self.attribute_tokens[attr_name]] if attr_name else []
            tid       = obj['track_id']

            self.sample_annotation_table.append({
                "token":           self.sample_annotation_tokens[tid][ts],
                "sample_token":    self.sample_tokens[ts],
                "instance_token":  self.instance_tokens[tid],
                "visibility_token": self.visibility_tokens["1"],
                "attribute_tokens": attr_toks,
                "translation":     pos_v.tolist(),
                "size":            [dims[1], dims[0], dims[2]],  # w, l, h
                "rotation":        quat.tolist(),
                "prev": self.sample_annotation_tokens[tid].get(prev_ts, ''),
                "next": self.sample_annotation_tokens[tid].get(next_ts, ''),
                "num_lidar_pts":   int(mask.sum()),
                "num_radar_pts":   0,
            })
