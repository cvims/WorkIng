# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import math
import cv2
import numpy as np
import concurrent.futures
from tqdm import tqdm

from utils.common import read_timesync_file, load_calibration_file
from utils.annotations import load_annotation_data, convert_labels_from_tracks_wise_to_timestamp_wise
from utils.camera import load_image, annotation_to_image
from utils.video import create_point_cloud_bev_image
from utils.lidar import read_extended_point_cloud_format_npz, project_point_cloud_to_image

from statistic.figure_utils import OUT_DIR


CAM_BORDER_COLORS = dict(
    front_right_camera=(102, 153, 255),   # Soft blue
    right_camera=(102, 255, 178),         # Mint green
    back_right_camera=(255, 204, 153),    # Warm beige

    front_left_camera=(178, 204, 255),    # Softer blue (desaturated)
    left_camera=(178, 255, 217),          # Softer mint (desaturated)
    back_left_camera=(255, 229, 204)      # Softer beige (desaturated)
)


def find_index_by_timesync_entry(timesync_content, sensor_name, timestamp):
    index = -1

    if sensor_name not in timesync_content:
        return index
    
    sensor_entries = timesync_content[sensor_name]
    for i, tup in enumerate(sensor_entries):
        sensor_ts = tup[0]
        if not sensor_ts:
            continue
        if int(sensor_ts) == int(timestamp):
            index = i
            break
    
    return index


def organize_pcd_and_images(pcd_data, cameras_data, annotation_data, add_image_border=True, **pcd_kwargs):
    """
    :param pcd_data: tuple of point cloud points and calibration info
    :param camera_data: list of tuples of images and corresponding calibration info
    """
    assert len(list(cameras_data.keys())) == 6, 'Organized for 6 input images.'

    _pcd_kwargs = dict(
        left_right_range=(-75, 75),
        forward_backward_range=(-125, 125),
        res=0.1,
        z_clip=(-5, 5),
        custom_center_point=(0, 0)
    )
    _pcd_kwargs.update(pcd_kwargs)

    pcd = pcd_data[0]
    vTl = pcd_data[1]['vTl']

    FIXED_HEIGHT = 1080 * 4  # HD height + 2 * HD height (for lidar)
    FIXED_WIDTH = 1920 * 3  # HD width

    # first row: first three images
    # second row: lidar point cloud
    # third row: last three images

    pcd_cloud_bev_with_annotations = create_point_cloud_bev_image(
        pcd=pcd,
        annotation_data=annotation_data,
        background_color=40,
        **_pcd_kwargs
    )

    imgs_with_annotations = dict()
    for cam_name in cameras_data:
        img, img_calib = cameras_data[cam_name]
        if img_calib is not None:
            K, D, K_undistorted, image_size, undistort_function, cTv, is_fisheye = img_calib.values()

            undistorted_img = undistort_function(img)
            img = undistorted_img
            # img = project_point_cloud_to_image(
            #     img=undistorted_img,
            #     pcd=pcd,
            #     K=K_undistorted, cTv=cTv, vTl=vTl, D=None
            # )

            imgs_with_annotations[cam_name] = annotation_to_image(
                img=img,
                annotations=annotation_data,
                vTl=vTl,
                cTv=cTv, K=K_undistorted, D=None
            )
        else:
            imgs_with_annotations[cam_name] = img

    # create empty image
    combined_img = np.zeros(shape=(FIXED_HEIGHT, FIXED_WIDTH, 3), dtype=np.uint8)

    if add_image_border is False:
        border_pad_px = 0
    else:
        border_pad_px = 15
    
    # place first three images
    for i, cam_name in enumerate(list(imgs_with_annotations.keys())[:3]):
        cam_img = imgs_with_annotations[cam_name]
        h, w = cam_img.shape[:2]
        if add_image_border:
            combined_img[:1080,i*1920:(i+1)*1920,:] = CAM_BORDER_COLORS[cam_name][::-1]
        
        combined_img[border_pad_px:1080-border_pad_px,i*1920+border_pad_px:(i+1)*1920-border_pad_px,:] = cam_img[border_pad_px:h-border_pad_px, border_pad_px:w-border_pad_px, :]

    # place last three images
    for i, cam_name in enumerate(list(imgs_with_annotations.keys())[3:6]):
        cam_img = imgs_with_annotations[cam_name]
        h, w = cam_img.shape[:2]
        if add_image_border:
            combined_img[3*1080:,i*1920:(i+1)*1920,:] = CAM_BORDER_COLORS[cam_name][::-1]
    
        combined_img[3*1080+border_pad_px:4*1080-border_pad_px,i*1920+border_pad_px:(i+1)*1920-border_pad_px,:] = cam_img[border_pad_px:h-border_pad_px, border_pad_px:w-border_pad_px, :]
    
    # place lidar (centered)
    combined_img[1080:3*1080,:,:] = cv2.resize(pcd_cloud_bev_with_annotations, dsize=(1920*3, 2*1080))

    return combined_img


def process_index(idx, data_path, lidar_name, timesync_content, calibration_content,
                  cameras, annotation_content, custom_pcd_kwargs, out_path):
    """Process a single index: load point cloud, images, annotate, and save."""
    ts_nanoseconds = timesync_content['timestamp_nanoseconds'][idx]
    lidar_info = timesync_content[lidar_name][idx]
    lidar_calib = calibration_content['lidars'][lidar_name]

    # Load all camera images for this index
    _cameras = {}
    for camera_name, img in cameras:
        if img is not None:
            _cameras[camera_name] = (img, None)
            continue

        cam_info = timesync_content[camera_name][idx]
        cam_path = os.path.join(data_path, camera_name, str(cam_info[0]) + cam_info[1])
        _cameras[camera_name] = (load_image(cam_path), calibration_content['cameras'][camera_name])

    organized_image = organize_pcd_and_images(
        (read_extended_point_cloud_format_npz(
            os.path.join(data_path, lidar_name, str(lidar_info[0]) + lidar_info[1])),
         lidar_calib),
        _cameras,
        annotation_content.get(ts_nanoseconds, None),
        add_image_border=True,
        **custom_pcd_kwargs
    )

    cv2.imwrite(out_path, organized_image)

    return out_path


if __name__ == '__main__':
    data_path = r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_day_1706'
    calibration_file_path = os.path.join(data_path, r'calibration.json')
    annotation_file_path = r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_day_1706.json'

    custom_pcd_kwargs = dict(
        left_right_range=(-60, 60),
        forward_backward_range=(-100, 100),
        res=0.1,
        z_clip=(-5, 5),
        custom_center_point=(0, 0)
    )

    lidar_name = 'middle_lidar'
    cameras = [
        ('front_right_camera', None),
        ('right_camera', None),
        ('back_right_camera', None),
        ('front_left_camera', cv2.resize(load_image('figures/inputs/carla_front_left_camera.png'), (1920, 1080))),
        ('left_camera', cv2.resize(load_image('figures/inputs/carla_left_camera.png'), (1920, 1080))),
        ('back_left_camera', cv2.resize(load_image('figures/inputs/carla_back_left_camera.png'), (1920, 1080))),
    ]

    out_dir = os.path.join(OUT_DIR, 'title_image')
    out_path = os.path.join(out_dir, 'title_image_final.jpg')

    timesync_path = os.path.join(data_path, 'timesync_info.csv')
    timesync_content = read_timesync_file(timesync_path)

    sensor_name = 'front_left_camera'
    sensor_timestamp = 1750164394236095905

    specific_index = find_index_by_timesync_entry(timesync_content, sensor_name, sensor_timestamp)

    calibration_content = load_calibration_file(calibration_file_path)

    annotation_content = load_annotation_data(annotation_file_path)
    annotation_content = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_content)

    if specific_index <= -1:
        print('Nothing to do.')
    else:
        # create dir
        os.makedirs(out_dir, exist_ok=True)

    process_index(
        idx=specific_index,
        data_path=data_path,
        lidar_name=lidar_name,
        timesync_content=timesync_content,
        calibration_content=calibration_content,
        cameras=cameras,
        annotation_content=annotation_content,
        custom_pcd_kwargs=custom_pcd_kwargs,
        out_path=out_path
    )
