# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import numpy as np
import uuid
import math
import os
import sys
import pickle
working_dir = os.path.abspath(os.path.join(os.path.abspath(__file__), '../../../3rdparty/workIng_playground/'))
print(working_dir)
sys.path.append(os.path.abspath(working_dir))
from adzoo.vad.configs._base_.name_mapping import NameMapping
from pprint import pp

NUSCENES_CATEGORIES = {'car': 0,
                       'truck': 1,
                       'trailer': 2,
                       'bus': 3,
                       'bicycle': 4,
                       'motorcycle': 5,
                       'pedestrian': 6,
                       'barrier': 7,
                       'other': 8}

CAM_NAME_MAP = {
    'CAM_LEFT': 'left_camera',
    'CAM_FRONT_LEFT': 'front_left_camera',
    'CAM_FRONT': 'front_camera',
    'CAM_FRONT_RIGHT': 'front_right_camera',
    'CAM_RIGHT': 'right_camera',
    'CAM_BACK_RIGHT': 'back_right_camera',
    'CAM_BACK': 'back_camera',
    'CAM_BACK_LEFT': 'back_left_camera',
} 

NUSCENES_CAM_MAP_REVERSE = {
    'left_camera': 'CAM_LEFT',
    'front_left_camera': 'CAM_FRONT_LEFT',
    'front_camera': 'CAM_FRONT',
    'front_right_camera': 'CAM_FRONT_RIGHT',
    'right_camera': 'CAM_RIGHT',
    'back_right_camera': 'CAM_BACK_RIGHT',
    'back_camera': 'CAM_BACK',
    'back_left_camera': 'CAM_BACK_LEFT',
}

CATEGORY_MAPPING_REVERSE = ['car',
                            'truck',
                            'trailer',
                            'bus',
                            'bicycle',
                            'motorcycle',
                            'pedestrian',
                            'barrier',
                            'other']
                            
def nuscenes_bbox_to_matrix(bbox_3d):
    """
    Converts a nuScenes 3D bounding box representation [x, y, z, l, w, h, yaw]
    to a 4x4 homogeneous transformation matrix.

    Args:
        bbox_3d (list or np.ndarray): A list or array containing 7 elements:
            [x, y, z, l, w, h, yaw]
            - (x, y, z): Center of the box in the global coordinate system.
            - (l, w, h): Length, width, and height of the box. (Not used for 
                         the pose matrix but part of the standard format).
            - yaw: Rotation angle around the z-axis in radians.

    Returns:
        np.ndarray: A 4x4 transformation matrix representing the pose
                    (position and orientation) of the bounding box.
    """
    
    # Extract the center coordinates (translation)
    x, y, z = bbox_3d[0], bbox_3d[1], bbox_3d[2]
    
    # Extract the yaw angle
    yaw = bbox_3d[6]
    
    # Calculate cosine and sine of the yaw
    c = np.cos(yaw)
    s = np.sin(yaw)
    
    # --- 1. Create the 3x3 Rotation Matrix (R) ---
    # Rotation around the z-axis
    R = np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ])
    
    # --- 2. Create the 3x1 Translation Vector (t) ---
    t = np.array([x, y, z])
    
    # --- 3. Combine into a 4x4 Homogeneous Matrix (T) ---
    T = np.eye(4)      # Start with a 4x4 identity matrix
    T[:3, :3] = R      # Set the top-left 3x3 part to the rotation matrix
    T[:3, 3] = t       # Set the last column's top 3 elements to the translation vector
    
    return T


def map_custom_category_to_nuscenes(custom_name):
    """
    Maps your custom category names to nuScenes integer labels.
    
    ***
    IMPORTANT: You MUST customize this function based on your dataset's 
    categories and the nuScenes categories you want to use.
    ***
    
    This is a placeholder example.
    """
    # Map your custom names to a nuScenes category name
    if custom_name in NameMapping.keys():
        category_name = NameMapping[custom_name]
    else:
        category_name = 'other'
        
    return NUSCENES_CATEGORIES.get(category_name, NUSCENES_CATEGORIES['other'])

def invert_pose(pose):
    inv_pose = np.eye(4)
    inv_pose[:3, :3] = np.transpose(pose[:3, :3])
    inv_pose[:3, -1] = - inv_pose[:3, :3] @ pose[:3, -1]
    return inv_pose


def convert_to_nuscenes(custom_data: dict) -> dict:
    """
    Converts a single frame from the custom dataset format to the 
    nuScenes-style dataloader format.
    """
    # --- 2. Initialize Output Dictionary ---
    nuscenes_data = {}

    # --- 3. Handle Top-Level Sample Info ---
    
    # nuScenes uses frame_idx, token, and timestamp
    nuscenes_data['frame_idx'] = custom_data['frame_idx']
    nuscenes_data['sample_idx'] = custom_data['frame_idx']
    nuscenes_data['token'] = str(uuid.uuid4())
    nuscenes_data['folder'] = custom_data['folder']
    nuscenes_data['timestamp'] = custom_data['frame_idx']/10
    nuscenes_data['ego_yaw'] = float(custom_data['ego_yaw']),
    nuscenes_data['world2lidar'] = custom_data['sensors']['LIDAR_TOP']['world2lidar'].tolist(),
    nuscenes_data['ego_vel'] = custom_data['ego_vel'].tolist(),
    nuscenes_data['ego_accel'] = custom_data['ego_accel'].tolist(),
    nuscenes_data['ego_rotation_rate'] = custom_data['ego_rotation_rate'].tolist(),
    
    # nuScenes 'ego2global' is the inverse of your 'world2ego'
    world2ego = custom_data['world2ego']
    ego2global = np.linalg.inv(world2ego)
    nuscenes_data['ego2global'] = ego2global.tolist()

    # --- 5. Handle Sensors (Images and LiDAR) ---
    
    nuscenes_data['images'] = {}
    nuscenes_data['cam_instances'] = {}
    nuscenes_data['lidar_points'] = {}
        
    lidar_data = custom_data['sensors']["LIDAR_TOP"]
    lidar2ego = lidar_data['lidar2ego']
    lidar_path = custom_data['sensors']['CAM_LEFT']['data_path'].replace('camera/rgb_left', 'lidar_top').replace('.jpg', '.laz')

    # Populate LiDAR data
    nuscenes_data['lidar_points'] = {
        'num_pts_feats': 4, 
        'lidar_path': lidar_path,
        'lidar2ego': lidar2ego.tolist(),
    }

    # Populate Camera data
    for sensor_name, sensor_data in custom_data['sensors'].items():
        if 'CAM' in sensor_name:
            # Get the corresponding nuScenes name
            nuscenes_cam_name = CAM_NAME_MAP.get(sensor_name)
            if not nuscenes_cam_name:
                print(f"Warning: No mapping found for {sensor_name}. Skipping.")
                continue

            cam2ego = sensor_data['cam2ego']
            intrinsic = sensor_data['intrinsic']
            intrinsic_pad = np.eye(4)
            intrinsic_pad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2cam = invert_pose(cam2ego) @ lidar2ego
            lidar2img = intrinsic_pad @ lidar2cam

            # Build the camera dictionary
            cam_dict = {
                'img_path': sensor_data['data_path'],
                'cam2img': sensor_data['intrinsic'].tolist(),
                'cam2ego': cam2ego.tolist(),
                'sample_data_token': str(uuid.uuid4()),
                'timestamp': nuscenes_data['timestamp'],
                'lidar2cam': lidar2cam.tolist(),
                'lidar2img': lidar2img.tolist(),
            }
            
            nuscenes_data['images'][nuscenes_cam_name] = cam_dict
            
            # Add empty list for 2D camera annotations (your format lacks them)
            nuscenes_data['cam_instances'][nuscenes_cam_name] = []

    # --- 6. Handle Ground Truth Annotations ---
    
    nuscenes_data['instances'] = []
    num_boxes = len(custom_data['gt_ids'])

    for i in range(num_boxes):
        custom_box = custom_data['gt_boxes'][i]
        custom_name = custom_data['gt_names'][i]
        
        # Get integer label from name
        label = map_custom_category_to_nuscenes(custom_name)
        
        bbox_3d = custom_box[:7].tolist()
        velocity = custom_box[7:9].tolist()

        instance_dict = {
            'bbox_label': label,
            'bbox_3d': bbox_3d,
            'bbox_3d_isvalid': True,
            'bbox_label_3d': label,
            'num_lidar_pts': int(custom_data['num_points'][i]),
            'num_radar_pts': 0, # Your format doesn't have radar points
            'velocity': velocity,
            'label_name': str(custom_name),
        }
        nuscenes_data['instances'].append(instance_dict)

    return nuscenes_data

def convert_from_nuscenes(nuscenes_data: dict) -> dict:
    """
    Converts a single sample from the nuScenes-style format back to the
    original custom format.

    WARNING: This is a lossy conversion. Many fields from the original
    format (e.g., ego velocity, controls, town name) do not exist
    in the nuScenes format and will be filled with placeholders.
    """    
    # --- 2. Initialize Output Dictionary ---
    custom_data = {}

    # --- 3. Handle Top-Level & Ego Pose Info ---
    
    custom_data['frame_idx'] = nuscenes_data['sample_idx']
    
    # Reconstruct ego pose
    ego2global = np.array(nuscenes_data['ego2global'])
    world2ego = np.linalg.inv(ego2global)
    custom_data['world2ego'] = world2ego
    
    # Extract translation from ego2global
    custom_data['ego_translation'] = ego2global[:3, 3]

    # Calculate yaw from the rotation matrix
    # This assumes a Z-up coordinate system where yaw is rotation around Z.
    R_global_ego = ego2global[:3, :3] # Rotation of ego frame relative to global
    yaw = np.arctan2(R_global_ego[1, 0], R_global_ego[0, 0])
    custom_data['ego_yaw'] = yaw

    # --- 4. Add Placeholders for Missing Data ---
    # These fields do not exist in the nuScenes sample and are faked.
    
    # Faked base path. Change this to your desired output root.
    base_folder_path = "$CARLA_DATASET_ROOT"
    custom_data['folder'] = base_folder_path

    custom_data['town_name'] = "Ingolstadt"
    custom_data['ego_vel'] = np.array([0.0, 0.0, 0.0])
    custom_data['ego_accel'] = np.array([0.0, 0.0, 0.0])
    custom_data['ego_rotation_rate'] = np.array([0.0, 0.0, 0.0])
    custom_data['ego_size'] = np.array([1.8, 4.8, 1.5]) # Placeholder size
    
    # Control/Planning info (all faked)
    custom_data['action_id'] = nuscenes_data.get('token', str(uuid.uuid4()))
    
    # Other actor poses (faked)
    custom_data['npc2world'] = np.array([]) # No info to reconstruct this

    # --- 5. Handle Sensors (Images and LiDAR) ---
    
    custom_data['sensors'] = {}
    
    # Loop over nuScenes images
    for nu_cam_name, cam_data in nuscenes_data['images'].items():
        custom_cam_name = NUSCENES_CAM_MAP_REVERSE.get(nu_cam_name)
        if not custom_cam_name:
            print(f"Warning: No reverse mapping for {nu_cam_name}. Skipping.")
            continue
            
        cam2ego = np.array(cam_data['cam2ego'])
        world2cam = cam2ego @ world2ego

        custom_data['sensors'][custom_cam_name] = {
            'cam2ego': cam_data['cam2ego'],
            'intrinsic': cam_data['cam2img'],
            # "lidar2cam": cam_data['lidar2cam'],
            'world2cam': world2cam,
            'data_path': cam_data["img_path"]  # Use original path
        }

    # Handle LiDAR data
    nu_lidar_data = nuscenes_data['lidar_points']
    lidar2ego = np.array(nu_lidar_data['lidar2ego'])
    
    # Re-calculate world2lidar: T_lidar_world = T_lidar_ego * T_ego_world
    world2lidar = lidar2ego @ world2ego

    # Reconstruct a plausible data_path
    custom_data['sensors']['LIDAR_TOP'] = {
        'lidar2ego': lidar2ego,
        'world2lidar': world2lidar,
        'data_path': nu_lidar_data['lidar_path']
    }

    # --- 6. Handle Ground Truth Annotations ---
    
    gt_ids = []
    gt_boxes = []
    gt_names = []
    num_points = []
    npc2world = []
    
    for i, instance in enumerate(nuscenes_data['instances']):
        # 'gt_ids': nuScenes doesn't have the original ID. 
        # We'll use the bbox_label as a placeholder ID.
        label_id = instance.get('bbox_label_3d', i)
        gt_ids.append(label_id)

        # 'gt_names': Map label ID back to name
        name = CATEGORY_MAPPING_REVERSE[label_id]
        gt_names.append(name)
        
        # 'num_points'
        num_points.append(instance.get('num_lidar_pts', -1))
        
        # 'gt_boxes': Merge bbox_3d [x,y,z,l,w,h,yaw] and velocity [vx,vy]
        bbox_3d = instance['bbox_3d']
        velocity = instance['velocity']
        
        gt_box = list(bbox_3d) + list(velocity)
        npc2ego = nuscenes_bbox_to_matrix(bbox_3d)  # Just to ensure conversion works
        gt_boxes.append(gt_box)
        npc2world.append(ego2global @ npc2ego)

    custom_data['gt_ids'] = np.array(gt_ids, dtype=np.int32)
    custom_data['gt_boxes'] = np.array(gt_boxes)
    custom_data['gt_names'] = np.array(gt_names)
    custom_data['num_points'] = np.array(num_points)
    custom_data['npc2world'] = np.array(npc2world)


    return custom_data

if __name__ == "__main__":
    # Load a sample custom data frame (replace with your actual data loading)
    anno_pickle_file = "$CARLA_DATASET_ROOT/infos/b2d_infos_train.pkl"

    with open(anno_pickle_file, 'rb') as f:
        custom_data = pickle.load(f)

    for frame_info in custom_data:
        nuscenes_frame = convert_to_nuscenes(frame_info)
        # pp(nuscenes_frame)
        custom_data = convert_from_nuscenes(nuscenes_frame)
        pp(frame_info)
        pp("----- Converted Back -----")
        pp(custom_data)
        break