# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from utils.video import create_lidar_bev_video, create_lidar_camera_video, create_lidar_camera_video, create_camera_video
from utils.common import read_lidar_file_paths, read_adma_file_paths, read_file_paths
import glob
from utils.lidar_point_correction import correct_lidar_point_clouds


if __name__ == '__main__':
    ##############################################################
    ############### CREATE LIDAR-CAMERA VIDEO FILE ###############
    ##############################################################

    # path to converted rosbag files (where timesync_info.csv and calibration.json is located)
    bagfile_name = 'day'
    base_extracted_bag_path = rf'$HIGHWAY_RAW_ROOT/final_dataset_structure/DrivIng/{bagfile_name}'

    # video_output_dir = r'$HIGHWAY_RAW_ROOT/rosbags_videos'
    video_output_dir = r'./output/'

    output_file_path_lidar_camera = os.path.join(video_output_dir, f'{bagfile_name}_lidar_camera.mp4')
    output_file_path_camera_only = os.path.join(video_output_dir, f'{bagfile_name}_camera.mp4')

    # annotation_file_path = rf'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/{bagfile_name}.json'
    annotation_file_path = None

    # make sure to use the correct frame rate! di_bags 10 fps, ci_bags 5 fps
    fps = 10

    # create_lidar_camera_video(
    #     base_extracted_bag_path, output_file_path_lidar_camera, annotation_file_path,
    #     fps=fps, res=0.1, left_right_range=(-100, 100), forward_backward_range=(-150, 150),
    #     undistort_images=True,
    #     num_workers=16,
    #     min_chunk_size=300,
    #     annotations_to_images=True
    # )

    create_camera_video(
        base_extracted_bag_path, output_file_path_camera_only, annotation_file_path,
        fps=fps,
        undistort_images=True,
        annotations_to_images=True,
        points_to_image=True,
        num_workers=16,
        min_chunk_size=300,
        img_size=(1080, 1920)
    )

    ##############################################################