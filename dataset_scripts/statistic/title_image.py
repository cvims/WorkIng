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
        K, D, K_undistorted, image_size, undistort_function, cTv = img_calib.values()

        img_with_pcd = project_point_cloud_to_image(
            img=undistort_function(img),
            pcd=pcd,
            K=K_undistorted, cTv=cTv, vTl=vTl, D=None
        )

        imgs_with_annotations[cam_name] = annotation_to_image(
            img=img_with_pcd,
            annotations=annotation_data,
            vTl=vTl,
            cTv=cTv, K=K_undistorted, D=None
        )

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
                  camera_names, annotation_content, custom_pcd_kwargs, out_dir):
    """Process a single index: load point cloud, images, annotate, and save."""
    ts_nanoseconds = timesync_content['timestamp_nanoseconds'][idx]
    lidar_info = timesync_content[lidar_name][idx]
    lidar_calib = calibration_content['lidars'][lidar_name]

    # Load all camera images for this index
    cameras = {}
    for camera_name in camera_names:
        cam_info = timesync_content[camera_name][idx]
        cam_path = os.path.join(data_path, camera_name, str(cam_info[0]) + cam_info[1])
        cameras[camera_name] = (load_image(cam_path), calibration_content['cameras'][camera_name])

    organized_image = organize_pcd_and_images(
        (read_extended_point_cloud_format_npz(
            os.path.join(data_path, lidar_name, str(lidar_info[0]) + lidar_info[1])),
         lidar_calib),
        cameras,
        annotation_content.get(ts_nanoseconds, None),
        add_image_border=True,
        **custom_pcd_kwargs
    )

    out_file = os.path.join(out_dir, f'{idx}_{ts_nanoseconds}.jpg')
    cv2.imwrite(out_file, organized_image)
    return out_file


def process_chunk(chunk_indices, data_path, lidar_name, timesync_content,
                  calibration_content, camera_names, annotation_content,
                  custom_pcd_kwargs, out_dir):
    """Process a chunk of indices sequentially."""
    processed_files = []
    for idx in chunk_indices:
        out_file = process_index(
            idx, data_path, lidar_name, timesync_content, calibration_content,
            camera_names, annotation_content, custom_pcd_kwargs, out_dir
        )
        processed_files.append(out_file)
    return processed_files


def parallel_process(indices, data_path, lidar_name, timesync_content,
                     calibration_content, camera_names, annotation_content,
                     custom_pcd_kwargs, out_dir, max_workers=8, chunk_size=300):
    """Process all indices in parallel using chunks with a progress bar."""
    os.makedirs(out_dir, exist_ok=True)

    # Split indices into chunks
    num_chunks = math.ceil(len(indices) / chunk_size)
    chunks = [indices[i*chunk_size:(i+1)*chunk_size] for i in range(num_chunks)]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_chunk,
                chunk,
                data_path,
                lidar_name,
                timesync_content,
                calibration_content,
                camera_names,
                annotation_content,
                custom_pcd_kwargs,
                out_dir
            )
            for chunk in chunks
        ]

        # Live progress bar for all frames
        total_frames = len(indices)
        with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
            for future in concurrent.futures.as_completed(futures):
                try:
                    processed_files = future.result()
                    pbar.update(len(processed_files))
                except Exception as e:
                    print(f"[ERROR] Failed processing chunk: {e}")



if __name__ == '__main__':
    data_path = r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_day_1706'
    calibration_file_path = r'calibration.json'
    annotation_file_path = r'di_day_1706.json'

    custom_pcd_kwargs = dict(
        left_right_range=(-75, 75),
        forward_backward_range=(-110, 110),
        res=0.1,
        z_clip=(-5, 5),
        custom_center_point=(0, 0)
    )

    lidar_name = 'middle_lidar'
    camera_names = [
        'front_right_camera',
        'right_camera',
        'back_right_camera',
        'front_left_camera',
        'left_camera',
        'back_left_camera'
    ]

    specific_index = None

    out_dir = os.path.join(OUT_DIR, 'title_images_samples')

    timesync_path = os.path.join(data_path, 'timesync_info.csv')
    timesync_content = read_timesync_file(timesync_path)

    calibration_content = load_calibration_file(calibration_file_path)

    annotation_content = load_annotation_data(annotation_file_path)
    annotation_content = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_content)

    indices = [i for i in range(len(annotation_content.keys()))][:15000]

    if specific_index is not None:
        indices = [specific_index]

    # create dir
    os.makedirs(out_dir, exist_ok=True)

    parallel_process(
        indices=indices,
        data_path=data_path,
        lidar_name=lidar_name,
        timesync_content=timesync_content,
        calibration_content=calibration_content,
        camera_names=camera_names,
        annotation_content=annotation_content,
        custom_pcd_kwargs=custom_pcd_kwargs,
        out_dir=out_dir,
        max_workers=16,
        chunk_size=300
    )
