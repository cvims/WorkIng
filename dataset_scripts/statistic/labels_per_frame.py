# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import tqdm
import numpy as np

from utils.annotations import convert_labels_from_tracks_wise_to_timestamp_wise

from statistic.figure_utils import DRIVING_COLOR_PALETTE_PRIMARY, DRIVING_COLOR_PALETTE_SECONDARY, OUT_DIR, apply_latex_style, plot_stacked_histogram, load_sequences

font_size = 16
apply_latex_style(font_size)


def prepare_labels_per_frame(timesync_content, annotation_data):
    labels_per_frame_counts = []

    # annotation data to timestamp wise format
    ts_annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)

    # iterate timesync timestamps and check for corresponding annotation data
    timestamps_nanoseconds = timesync_content['timestamp_nanoseconds']
    for ts_nanoseconds in tqdm.tqdm(timestamps_nanoseconds, total=len(timestamps_nanoseconds), desc='Calculating the class distribution.'):
        if ts_nanoseconds in ts_annotation_data:
            labels_per_frame_counts.append(len(ts_annotation_data[ts_nanoseconds]))
        else:
            labels_per_frame_counts.append(0)

    return labels_per_frame_counts


def plot_labels_per_frame(plot_content, plot_names, bar_colors, save_paths: list, avg_line_colors: list = None, figsize=(4, 4), bins=None, y_max=None):
    if bins is None:
        bins = np.arange(11) * 5
    else:
        diffs = np.diff(bins)
        assert np.allclose(diffs, diffs[0]), 'Bins must be equally distributed, e.g. [0, 5, 10, 15, ...].'
    assert (len(bins) - 1) % 5 == 0, 'Bins must be a multiple of 5 (including 0, +1). For example 6, 11, 16, ....'

    plot_stacked_histogram(
        plot_content, plot_names, bar_colors, save_paths,
        x_label='Number of 3D box labels',
        y_label='Number of frames',
        bins=bins,
        avg_line_colors=avg_line_colors,
        figsize=figsize,
        y_max=y_max,
    )


if __name__ == '__main__':
    outdir_file_path_pdf = os.path.join(OUT_DIR, 'labels_per_frame.pdf')
    outdir_file_path_svg = os.path.join(OUT_DIR, 'labels_per_frame.svg')

    timesync_file_paths = [
        r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_day_1706',
        r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_dusk_2506',
        r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_night_2506',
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
        prepare_labels_per_frame(timesync_content, annotation_data) for timesync_content, annotation_data in zip(timesync_contents, corresponding_annotation_data)
    ]

    avg_line_colors = [DRIVING_COLOR_PALETTE_SECONDARY[n] for n in corresponding_names_for_plot]

    plot_labels_per_frame(
        plot_content,
        corresponding_names_for_plot,
        bar_colors,
        [outdir_file_path_pdf, outdir_file_path_svg],
        avg_line_colors
    )
