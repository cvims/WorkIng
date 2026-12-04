# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import re
import gzip
import json
import random
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.codes import CLASS_COLOR_CODES

ROUTE_XML_DIR = "WorkIng_CARLA/leaderboard_autopilot/data/WorkIng-CARLA"
RESULTS_DIR   = "$CARLA_DATASET_ROOT/results/expert_traj"

# (base_scenario, follow_scenario) pairs per workzone category
SCENARIO_CATEGORIES = {
    "SingleLaneClosure":           ("BasicRoadwork",           "FollowLeadingVehicle_BasicRoadwork"),
    "LateralLaneShift":        ("BoundaryWorkzone",        "FollowLeadingVehicle_BoundaryWorkzone"),
    "HalfRoadClosure": ("Bidirectional4LaneWorkzone", "FollowLeadingVehicle_Bidirectional4LaneWorkzone"),
    "DoubleLaneClosure":       ("DoubleLaneClosure",       "FollowLeadingVehicle_DoubleLaneClosure"),
    "ShoulderWorkZone":          ("ThreeLaneShift",          "FollowingLeadingVehicle_ThreeLaneShift"),
    "InteriorWorkZone":     ("InteriorLaneClosure",     "FollowLeadingVehicle_InteriorLaneClosure"),
}

# Weather thresholds — routes exceeding any limit are excluded
WEATHER_MAX_PRECIPITATION = 50   # >= 60 is heavy rain
WEATHER_MAX_FOG_DENSITY   = 20   # >= 50 is heavy fog
WEATHER_MIN_SUN_ALTITUDE  = 15   # < 15 is dark / night

_FOLDER_RE = re.compile(r"^(.+)_route(\d+)_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}$")


def _load_route_map(xml_key: str) -> Dict[int, Tuple[str, dict]]:
    """Return {position_index: (scenario_type, weather)} for the given XML key.

    'route0' in a folder name is the 0th <route> element in the XML (by
    position), not the route whose id attribute equals 0.
    Weather is taken from the first <weather> tag (route start conditions).
    """
    xml_path = os.path.join(ROUTE_XML_DIR, f"{xml_key}.xml")
    if not os.path.exists(xml_path):
        return {}
    tree = ET.parse(xml_path)
    result = {}
    for idx, route in enumerate(tree.getroot().findall("route")):
        scenario = route.find(".//scenario")
        if scenario is None:
            continue
        weather_el = route.find(".//weather")
        weather = {k: float(v) for k, v in weather_el.attrib.items()
                   if k != "route_percentage"} if weather_el is not None else {}
        result[idx] = (scenario.get("type", ""), weather)
    return result


_COLLISION_KEYS = ("collisions_layout", "collisions_pedestrian", "collisions_vehicle")


def _load_result_map(xml_key: str) -> Dict[int, bool]:
    """Return {route_idx: is_clean} for the given XML key.

    is_clean = True when status is Completed/Perfect and no collision infractions.
    Missing results file → all routes assumed clean (don't over-exclude).
    """
    result_file = xml_key.replace("_expert_traj", "") + ".json"
    result_path = os.path.join(RESULTS_DIR, result_file)
    if not os.path.exists(result_path):
        return {}
    with open(result_path) as f:
        data = json.load(f)
    records = data.get("_checkpoint", {}).get("records", [])
    result = {}
    for idx, rec in enumerate(records):
        status = rec.get("status", "")
        failed = status.startswith("Failed")
        infractions = rec.get("infractions", {})
        has_collision = any(infractions.get(k) for k in _COLLISION_KEYS)
        result[idx] = not failed and not has_collision
    return result


def _has_good_weather(weather: dict) -> bool:
    """Return True if the weather is suitable for a presentation recording."""
    return (
        weather.get("precipitation", 0) <= WEATHER_MAX_PRECIPITATION
        and weather.get("fog_density", 0) <= WEATHER_MAX_FOG_DENSITY
        and weather.get("sun_altitude_angle", 90) >= WEATHER_MIN_SUN_ALTITUDE
    )


def auto_select_samples(data_root: str, seed: Optional[int] = None) -> Dict[str, List[str]]:
    """
    Scan *data_root* and return one base + one follow recording path per
    workzone category, structured as the `scenarios` dict expected by the
    video writer. Recordings with heavy rain, heavy fog, or dark/night
    conditions are excluded.

    Returns:
        {category_name: [base_path, follow_path]}
    """
    rng = random.Random(seed)
    _xml_cache:    Dict[str, Dict[int, Tuple[str, dict]]] = {}
    _result_cache: Dict[str, Dict[int, bool]] = {}

    # Collect recording paths grouped by scenario type, weather + result filtered
    by_type: Dict[str, List[str]] = {}
    for town_dir in sorted(os.listdir(data_root)):
        town_path = os.path.join(data_root, town_dir)
        if not os.path.isdir(town_path):
            continue
        for folder in os.listdir(town_path):
            m = _FOLDER_RE.match(folder)
            if not m:
                continue
            xml_key, route_idx_str = m.group(1), m.group(2)
            route_idx = int(route_idx_str)

            if xml_key not in _xml_cache:
                _xml_cache[xml_key] = _load_route_map(xml_key)
            if xml_key not in _result_cache:
                _result_cache[xml_key] = _load_result_map(xml_key)

            entry = _xml_cache[xml_key].get(route_idx)
            if entry is None:
                continue
            scenario_type, weather = entry

            result_map = _result_cache[xml_key]
            is_clean = result_map.get(route_idx, True)  # missing = assume clean

            if scenario_type and _has_good_weather(weather) and is_clean:
                by_type.setdefault(scenario_type, []).append(
                    os.path.join(town_path, folder)
                )

    selected: Dict[str, List[str]] = {}
    for cat_name, (base_type, follow_type) in SCENARIO_CATEGORIES.items():
        base_paths   = by_type.get(base_type, [])
        follow_paths = by_type.get(follow_type, [])
        if not base_paths:
            print(f"Warning: no clean recordings found for {base_type}")
            continue
        if not follow_paths:
            print(f"Warning: no clean recordings found for {follow_type}")
            continue
        selected[cat_name] = [rng.choice(base_paths), rng.choice(follow_paths)]

    return selected


scenarios = {
    "Single_Lane_Closure": ["$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_0_expert_traj_route4_10_09_13_36_13",
                            "$CARLA_DATASET_ROOT/data/routes_town04/routes_town04_2_expert_traj_route1_10_20_10_14_58",],
    "Double_Lane_Closure": ["$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_0_expert_traj_route20_10_09_16_23_09",
                            "$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_0_expert_traj_route19_10_09_16_12_47",],
    "Half_Road_Closure": ["$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_0_expert_traj_route14_10_09_15_15_52",
                          "$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_0_expert_traj_route11_10_09_14_46_50",],
    "Three_Lane_Shift": ["$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_3_expert_traj_route10_10_09_14_56_30",
                          "$CARLA_DATASET_ROOT/data/routes_town06/routes_town06_3_expert_traj_route12_10_09_15_18_42"],
    "Interior_Lane_Closure": ["$CARLA_DATASET_ROOT/data/routes_town05/routes_town05_3_expert_traj_route18_10_03_13_32_21",
                              "$CARLA_DATASET_ROOT/data/routes_town05/routes_town05_3_expert_traj_route15_10_03_13_05_58",],
    "Boundary_Lane_Closure": ["$CARLA_DATASET_ROOT/data/routes_town12/routes_town12_2_expert_traj_route16_10_03_13_48_53",
                              "$CARLA_DATASET_ROOT/data/routes_town12/routes_town12_2_expert_traj_route12_10_03_13_06_19"],
}

def get_image_paths_from_folder(folder_path):
    """Stores file paths instead of loading full images to save memory."""
    paths = []
    # Check if directory exists to avoid errors
    if not os.path.exists(folder_path):
        print(f"Warning: Directory not found - {folder_path}")
        return paths

    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith((".jpg", ".png")):
            paths.append(os.path.join(folder_path, filename))
    return paths

def resize_and_crop(img, resize_dim=(int(640*1.5), int(360*1.5)), crop_dim=(int(480*1.5), 360)):
    """First resizes the image, then crops from the center."""
    # 1. Resize the image
    resized_img = cv2.resize(img, resize_dim)
    
    # 2. Calculate center crop coordinates
    h, w = resized_img.shape[:2]
    crop_w, crop_h = crop_dim
    
    start_x = w // 2 - crop_w // 2
    start_y = h // 2 - crop_h // 2
    
    # 3. Crop and return
    return resized_img[start_y : start_y + crop_h, start_x : start_x + crop_w]


# ---------- Overlay helpers ----------

# TOP_DOWN camera native resolution (must match sensor config)
_ORIG_W, _ORIG_H = 1600, 900
# Matches resize_and_crop default args
_RESIZE_W, _RESIZE_H = int(640 * 1.5), int(360 * 1.5)   # 960 x 540
_CROP_W,   _CROP_H   = int(480 * 1.5), 360               # 720 x 360

_VEHICLE_BASE_TO_KEY = {
    "car": "Car", "van": "Van", "bus": "Bus", "truck": "Truck",
    "motorcycle": "Motorcycle", "bicycle": "Cyclist",
}
_TRAJ_COLOR = (0, 220, 255)   # bright yellow in BGR


def _get_bbox_color(bbox):
    cls = bbox.get("class", "")
    if cls == "ego_vehicle":
        return None
    if cls == "vehicle":
        key = _VEHICLE_BASE_TO_KEY.get(bbox.get("base_type", "").lower(), "OtherVehicle")
        return CLASS_COLOR_CODES.get(key, CLASS_COLOR_CODES["Other"])
    if cls == "walker":
        return CLASS_COLOR_CODES["Pedestrian"]
    if cls == "traffic_sign":
        return CLASS_COLOR_CODES["Other"]
    return None


def _project_world_pts(pts_3d, world2cam, K):
    """Project Nx3 world points to Nx2 original-image pixel coords.

    Returns (px, py, valid_mask).
    """
    pts_3d = np.asarray(pts_3d, dtype=np.float64)
    N = pts_3d.shape[0]
    pts_h = np.hstack([pts_3d, np.ones((N, 1))])
    cam = (world2cam @ pts_h.T).T               # Nx4
    z = cam[:, 2]
    valid = z > 0.1
    safe_z = np.where(valid, z, 1.0)
    px = (K[0, 0] * cam[:, 0] / safe_z + K[0, 2]).astype(int)
    py = (K[1, 1] * cam[:, 1] / safe_z + K[1, 2]).astype(int)
    return px, py, valid


def draw_overlays(img, img_path):
    """Draw 3-D bounding boxes and ego future trajectory on the original-res image.

    Works on the raw 1600x900 image BEFORE resize_and_crop so that
    scaling happens automatically during the crop step.
    """
    # Derive anno and measurement paths from image path
    parts = img_path.replace("\\", "/").split("/")
    try:
        cam_idx = next(i for i, p in enumerate(parts) if p == "camera")
    except StopIteration:
        return img
    base = "/".join(parts[:cam_idx])
    stem = os.path.splitext(parts[-1])[0]       # e.g. "00000"
    anno_path = f"{base}/anno/{stem}.json.gz"
    meas_path = f"{base}/measurements/{int(stem) // 4:04d}.json.gz"

    if not os.path.exists(anno_path) or not os.path.exists(meas_path):
        return img

    with gzip.open(anno_path) as f:
        anno = json.load(f)
    with gzip.open(meas_path) as f:
        meas = json.load(f)

    sensor = anno["sensors"]["TOP_DOWN"]
    world2cam = np.array(sensor["world2cam"], dtype=np.float64)
    K = np.array(sensor["intrinsic"], dtype=np.float64)

    # --- Bounding boxes ---
    for bbox in anno["bounding_boxes"]:
        color = _get_bbox_color(bbox)
        if color is None or not bbox.get("world_cord"):
            continue
        px, py, valid = _project_world_pts(bbox["world_cord"], world2cam, K)
        pts = np.stack([px[valid], py[valid]], axis=1)
        if len(pts) < 3:
            continue
        hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.int32))
        cv2.polylines(img, [hull], True, color, 6)

    # --- Ego future trajectory ---
    ego_matrix = np.array(meas["ego_matrix"], dtype=np.float64)
    world_traj = []
    for pt in meas.get("route", []):
        wp = ego_matrix @ np.array([pt[0], pt[1], 0.0, 1.0])
        world_traj.append(wp[:3])

    if world_traj:
        wt = np.array(world_traj)
        px, py, valid = _project_world_pts(wt, world2cam, K)
        vx, vy = px[valid], py[valid]
        for j in range(len(vx) - 1):
            cv2.line(img, (int(vx[j]), int(vy[j])), (int(vx[j+1]), int(vy[j+1])), _TRAJ_COLOR, 5)
        for j in range(len(vx)):
            cv2.circle(img, (int(vx[j]), int(vy[j])), 10, _TRAJ_COLOR, -1)

    return img


if __name__ == "__main__":
    DATA_ROOT = "$CARLA_DATASET_ROOT/data"
    active_scenarios = auto_select_samples(DATA_ROOT)
    if not active_scenarios:
        print("Falling back to manually specified scenarios.")
        active_scenarios = scenarios

    print("Selected recordings:")
    for cat, paths in active_scenarios.items():
        print(f"  {cat}:")
        for p in paths:
            print(f"    {p}")

    # 1. Collect image PATHS for each scenario
    video_images_paths = {}
    for scenario, paths in active_scenarios.items():
        video_images_paths[scenario] = []
        for path in paths:
            image_path = os.path.join(path, "camera", "rgb_top_down")
            video_images_paths[scenario].extend(get_image_paths_from_folder(image_path))
            
    # 2. Find the minimum frame count across all scenarios
    # This ensures we don't get an 'IndexError' if one folder has fewer images than another.
    scenario_names = list(active_scenarios.keys())
    min_frames = min([len(paths) for paths in video_images_paths.values()])
    
    if min_frames == 0:
        print("Error: One or more scenarios have no images. Cannot create video.")
        exit()
        
    print(f"Creating video with {min_frames} frames...")

    # 3. Setup Video Writer configurations
    # cell size matches resize_and_crop output: crop_dim=(720, 360)
    cell_width, cell_height = 720, 360
    grid_cols, grid_rows = 3, 2

    out_width = cell_width * grid_cols   # 2160
    out_height = cell_height * grid_rows # 720
    fps = 15.0

    out_dir = "./tmp"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "scenarios_3x2_grid.avi")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out_video = cv2.VideoWriter(out_path, fourcc, fps, (out_width, out_height))
    if not out_video.isOpened():
        raise RuntimeError(f"VideoWriter failed to open: {out_path}")

    # 4. Loop through each frame index and build the grid
    for i in range(min_frames):
        grid_frames = []
        
        for scenario in scenario_names:
            img_path = video_images_paths[scenario][i]
            img = cv2.imread(img_path)
            
            if img is None:
                img = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
            else:
                # img = draw_overlays(img, img_path)
                img = resize_and_crop(img)
            
            # Add a label so you know which scenario you're looking at
            cv2.putText(img, scenario, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (255, 255, 255), 2, cv2.LINE_AA)
            grid_frames.append(img)
        
        # 5. Arrange into a 3x2 grid using NumPy
        # Row 1 has the first 3 scenarios, Row 2 has the last 3 scenarios
        row1 = np.hstack(grid_frames[0:3])
        row2 = np.hstack(grid_frames[3:6])
        grid = np.vstack([row1, row2])
        
        # 6. Write the combined grid frame to the video
        out_video.write(grid)

        # Optional progress tracker
        if i % 100 == 0:
            print(f"Processed frame {i}/{min_frames}...")

    # Clean up
    out_video.release()
    print(f"Success! Video saved as '{out_path}'")