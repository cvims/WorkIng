# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

# This script creates single cam and lidar video from a specific timestamp range
# given the initial timestamp and the duration in seconds.
# It additionally creates a new timesync file and annotation file (in gps coordinates) for the exact timeframe
# the gps-formatted annotation file is/can be used for creating the exact replay in CARLA.

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import json
import numpy as np
from utils.common import read_timesync_file, create_timesync_file_with_indices, load_calibration_file, create_time_sync_file
from utils.annotations import load_annotation_data, convert_labels_from_tracks_wise_to_timestamp_wise
from utils.video import create_camera_video_by_timesync_content, create_lidar_camera_video_by_timesync_content, create_lidar_bev_video_by_timesync_content
from data_conversion.create_geo_ref_format import convert_annotation_data_to_geo_ref_format


def get_timestamp_indices(timesync_data, initial_timestamp, duration, timesync_hz, closest=True):
    # timestamp has to match exactly
    timestamps_nanoseconds = timesync_data['timestamp_nanoseconds']
    if not closest:
        initial_index = timestamps_nanoseconds.index(initial_timestamp)
        if initial_index < 0:
            raise Exception('Initial timestamp not found timestamp')
    else:
        ts = np.asarray(timestamps_nanoseconds)

        # compute absolute differences
        diffs = np.abs(ts - initial_timestamp)

        # index of closest timestamp
        initial_index = int(np.argmin(diffs))

    frames_to_add = duration * timesync_hz

    start_index, end_index = initial_index, initial_index + frames_to_add

    return start_index, end_index


if __name__ == '__main__':
    # config

    # in seconds
    # defines the seconds in timesync content, e. g. if the timesync content has a hz rate of 10
    # then 1 second contains 10 frames
    duration = 20
    video_frame_rate = 10
    timesync_hz = 10

    # initial_timestamp = 1750163994486095905 # exact timestamp in nanoseconds
    initial_timestamp = 1750164672750979900

    # paths
    data_dir = r'$HIGHWAY_RAW_ROOT/final_dataset_structure/DrivIng'

    sequence_name = 'day'
    sequence_dir = os.path.join(data_dir, sequence_name)

    out_dir = rf'./output/videos/{sequence_name}/urban/1/middle_lidar'

    # sensor data
    lidar_name = 'middle_lidar'

    cameras_to_generate = [
        'right_camera',
    ]

    # processing
    # load timesync data
    timesync_data = read_timesync_file(os.path.join(sequence_dir, 'timesync_info.csv'))
    ts_start_idx, ts_end_idx = get_timestamp_indices(timesync_data, initial_timestamp, duration, timesync_hz)
    timesync_data_cut = create_timesync_file_with_indices(timesync_data, [i for i in range(ts_start_idx, ts_end_idx + 1)])

    # process annotation file according to timesync data
    annotation_data = load_annotation_data(os.path.join(sequence_dir, 'annotations.json'))
    annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)
    calibration_data = load_calibration_file(os.path.join(sequence_dir, 'calibration.json'))

    annotations_geo_ref = convert_annotation_data_to_geo_ref_format(
        data_path=sequence_dir,
        timesync_content=timesync_data_cut,
        annotation_data=annotation_data,
        calibration_data=calibration_data
    )

    # save new timesync data abd geo-refed annotations
    timesync_data_out_path = os.path.join(out_dir)
    create_time_sync_file(timesync_data_cut, timesync_data_out_path, print_success=True)

    with open(os.path.join(out_dir, 'annotations.json'), 'w') as f:
        json.dump(annotations_geo_ref, f)
    print('New annotations file saved.')

    # # generate lidar video
    # if lidar_name:
    #     out_dir_normal = os.path.join(out_dir, 'lidar_plain')
    #     create_lidar_bev_video_by_timesync_content(
    #         base_path=sequence_dir,
    #         output_dir=out_dir_normal,
    #         timesync_content=timesync_data_cut,
    #         fps=video_frame_rate,
    #         left_right_range=(-50, 50),
    #         forward_backward_range=(-100, 100),
    #         res=0.1,
    #         z_clip=(-3, 5),
    #         num_workers=16,
    #         img_size=(1080, 1920)
    #     )


    # # generate camera videos
    # if cameras_to_generate:
    #     out_dir_normal = os.path.join(out_dir, 'camera_plain')
    #     create_camera_video_by_timesync_content(
    #         base_path=sequence_dir,
    #         output_dir=out_dir_normal,
    #         timesync_content=timesync_data_cut,
    #         camera_names=cameras_to_generate,
    #         fps=video_frame_rate,
    #         undistort_image=True,
    #         annotations_to_images=False,
    #         points_to_image=False,
    #         num_workers=16,
    #         min_chunk_size=100,
    #         img_size=(1080, 1920)
    #     )
    
    #     out_dir_with_annotations = os.path.join(out_dir, 'camera_with_annotations')
    #     create_camera_video_by_timesync_content(
    #         base_path=sequence_dir,
    #         output_dir=out_dir_with_annotations,
    #         timesync_content=timesync_data_cut,
    #         camera_names=cameras_to_generate,
    #         fps=video_frame_rate,
    #         undistort_image=True,
    #         annotations_to_images=True,
    #         points_to_image=False,
    #         num_workers=16,
    #         min_chunk_size=100,
    #         img_size=(1080, 1920)
    #     )

    #     out_dir_with_lidar = os.path.join(out_dir, 'camera_with_pcd')
    #     create_camera_video_by_timesync_content(
    #         base_path=sequence_dir,
    #         output_dir=out_dir_with_lidar,
    #         timesync_content=timesync_data_cut,
    #         camera_names=cameras_to_generate,
    #         fps=video_frame_rate,
    #         undistort_image=True,
    #         annotations_to_images=False,
    #         points_to_image=True,
    #         num_workers=16,
    #         min_chunk_size=100,
    #         img_size=(1080, 1920)
    #     )

    #     out_dir_with_lidar_and_annotations = os.path.join(out_dir, 'camera_with_pcd_and_annotations')
    #     create_camera_video_by_timesync_content(
    #         base_path=sequence_dir,
    #         output_dir=out_dir_with_lidar_and_annotations,
    #         timesync_content=timesync_data_cut,
    #         camera_names=cameras_to_generate,
    #         fps=video_frame_rate,
    #         undistort_image=True,
    #         annotations_to_images=True,
    #         points_to_image=True,
    #         num_workers=16,
    #         min_chunk_size=100,
    #         img_size=(1080, 1920)
    #     )
    

    # if lidar_name and cameras_to_generate:
        # out_dir_combined = os.path.join(out_dir, 'lidar_and_camera_plain')
        # create_lidar_camera_video_by_timesync_content(
        #     base_path=sequence_dir,
        #     output_dir=out_dir_combined,
        #     timesync_content=timesync_data_cut,
        #     fps=video_frame_rate,
        #     left_right_range=(-50, 50),
        #     forward_backward_range=(-100, 100),
        #     res=0.1,
        #     z_clip=(-3, 5),
        #     undistort_images=True,
        #     annotations_to_images=False,
        #     points_to_image=False,
        #     num_workers=16,
        #     min_chunk_size=100,
        # )

        # out_dir_with_annotations = os.path.join(out_dir, 'lidar_and_camera_with_annotations')
        # create_lidar_camera_video_by_timesync_content(
        #     base_path=sequence_dir,
        #     output_dir=out_dir_with_annotations,
        #     timesync_content=timesync_data_cut,
        #     fps=video_frame_rate,
        #     left_right_range=(-50, 50),
        #     forward_backward_range=(-100, 100),
        #     res=0.1,
        #     z_clip=(-3, 5),
        #     undistort_images=True,
        #     annotations_to_images=True,
        #     points_to_image=False,
        #     num_workers=16,
        #     min_chunk_size=100,
        # )

        # out_dir_with_lidar = os.path.join(out_dir, 'lidar_and_camera_with_pcd')
        # create_lidar_camera_video_by_timesync_content(
        #     base_path=sequence_dir,
        #     output_dir=out_dir_with_lidar,
        #     timesync_content=timesync_data_cut,
        #     fps=video_frame_rate,
        #     left_right_range=(-50, 50),
        #     forward_backward_range=(-100, 100),
        #     res=0.1,
        #     z_clip=(-3, 5),
        #     undistort_images=True,
        #     annotations_to_images=False,
        #     points_to_image=True,
        #     num_workers=16,
        #     min_chunk_size=100,
        # )

        # out_dir_with_lidar_and_annotations = os.path.join(out_dir, 'lidar_and_camera_with_pcd_and_annotations')
        # create_lidar_camera_video_by_timesync_content(
        #     base_path=sequence_dir,
        #     output_dir=out_dir_with_lidar_and_annotations,
        #     timesync_content=timesync_data_cut,
        #     fps=video_frame_rate,
        #     left_right_range=(-50, 50),
        #     forward_backward_range=(-100, 100),
        #     res=0.1,
        #     z_clip=(-3, 5),
        #     undistort_images=True,
        #     annotations_to_images=True,
        #     points_to_image=True,
        #     num_workers=16,
        #     min_chunk_size=100,
        # )
