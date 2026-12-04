# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import tqdm
import numpy as np
from scipy.spatial.transform import Rotation as R

from utils.common import load_calibration_file
from utils.annotations import convert_labels_from_tracks_wise_to_timestamp_wise

from statistic.figure_utils import DRIVING_COLOR_PALETTE_PRIMARY, DRIVING_COLOR_PALETTE_SECONDARY, OUT_DIR, apply_latex_style, plot_stacked_histogram, load_sequences

font_size = 16
apply_latex_style(font_size)


def prepare_rotations_per_label(timesync_content, annotation_data, vTl):
    def yaw_to_rotmat(yaw):
        return R.from_euler('z', yaw).as_matrix()

    def rotmat_to_yaw(R_mat):
        return R.from_matrix(R_mat).as_euler('zxy')[0]  # get yaw around z
    rotations_per_label = []

    # annotation data to timestamp wise format
    ts_annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)

    # iterate timesync timestamps and check for corresponding annotation data
    timestamps_nanoseconds = timesync_content['timestamp_nanoseconds']
    for ts_nanoseconds in tqdm.tqdm(timestamps_nanoseconds, total=len(timestamps_nanoseconds), desc='Calculating the class distribution.'):
        if ts_nanoseconds in ts_annotation_data:
            for t_data in ts_annotation_data[ts_nanoseconds]:
                R_lidar = yaw_to_rotmat(t_data['orientation'])
                R_vehicle = vTl[:3, :3] @ R_lidar
                yaw_vehicle = rotmat_to_yaw(R_vehicle)
                if yaw_vehicle < 0:
                    yaw_vehicle += 2 * np.pi  # wrap to [0, 2pi)
                rotations_per_label.append(np.rad2deg(yaw_vehicle))

    return rotations_per_label


def plot_rotations_per_label(plot_content, plot_names, bar_colors, save_paths: list, avg_line_colors: list = None, figsize=(4, 4)):
    bins = np.arange(0, 361, 30)
    plot_stacked_histogram(
        plot_content, plot_names, bar_colors, save_paths,
        x_label='Rotation in degree',
        y_label='Number of 3D box labels',
        bins=bins,
        avg_line_colors=avg_line_colors,
        figsize=figsize,
    )


if __name__ == '__main__':
    outdir_file_path_pdf = os.path.join(OUT_DIR, 'rotations_per_label.pdf')
    outdir_file_path_svg = os.path.join(OUT_DIR, 'rotations_per_label.svg')

    calibration_file_path = r'/path/to/calibration.json'
    calibration_data = load_calibration_file(calibration_file_path)
    vTl = calibration_data['lidars']['middle_lidar']['vTl']

    timesync_file_paths = [
        r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_day_1706',
        r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_dusk_2506',
        r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_night_2506'
    ]
    corresponding_annotation_files = [
        r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_day_1706.json',
        r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_dusk_2506.json',
        r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_night_2506.json'
    ]

    timesync_contents, corresponding_annotation_data = load_sequences(timesync_file_paths, corresponding_annotation_files)

    corresponding_names_for_plot = [
        'Day',
        'Dusk',
        'Night'
    ]

    bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY[n] for n in corresponding_names_for_plot]

    # PREPARE DATA FOR PLOT
    plot_content = [
        prepare_rotations_per_label(timesync_content, annotation_data, vTl) for timesync_content, annotation_data in zip(timesync_contents, corresponding_annotation_data)
    ]

    # avg_line_colors = [DRIVING_COLOR_PALETTE_SECONDARY[n] for n in corresponding_names_for_plot]
    avg_line_colors = None

    plot_rotations_per_label(
        plot_content,
        corresponding_names_for_plot,
        bar_colors,
        [outdir_file_path_pdf, outdir_file_path_svg],
        avg_line_colors
    )
