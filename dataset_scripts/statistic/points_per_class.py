# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import tqdm
import numpy as np

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from utils.video import annotation_to_corners_3d
from utils.annotations import convert_labels_from_tracks_wise_to_timestamp_wise
from utils.lidar import read_extended_point_cloud_format_npz

from statistic.figure_utils import DRIVING_COLOR_PALETTE_PRIMARY, OUT_DIR, OBJECT_CLASSES_ORDERED, create_empty_object_class_dict, object_class_name_converter, thousands_formatter, apply_latex_style, plot_avg_per_class, load_sequences

font_size = 20
apply_latex_style(font_size)


def points_in_3d_box(points: np.ndarray, box_corners: np.ndarray) -> int:
    """
    Checks how many points lie inside an oriented 3D bounding box.
    """
    # Convert to float32 once (avoid dtype mismatches)
    points = np.asarray(points, dtype=np.float32)
    box_corners = np.asarray(box_corners, dtype=np.float32)

    # Compute center and local axes
    center = box_corners.mean(axis=0, dtype=np.float32)

    # Derive 3 box directions from 3 edges (consistent with annotation_to_corners_3d)
    edges = np.stack([
        box_corners[3] - box_corners[0],  # length (x)
        box_corners[1] - box_corners[0],  # width  (y)
        box_corners[4] - box_corners[0],  # height (z)
    ])

    # Compute half-lengths and normalize axes in one go
    half_lengths = 0.5 * np.linalg.norm(edges, axis=1)
    axes = edges / (2 * half_lengths[:, None])  # divide by half-length*2 == full length

    # Translate points to box center (in one allocation)
    rel = points - center

    # Project all points at once (matrix multiplication, much faster)
    # shape: (N, 3)
    proj = rel @ axes.T

    # Check inside bounds (vectorized, single allocation)
    inside_mask = np.all(np.abs(proj) <= half_lengths, axis=1)

    return int(inside_mask.sum())


def _process_timestamp_chunk(chunk, timesync_content, ts_annotation_data, data_path):
    """Helper to process one chunk of timestamps (executed in subprocess)."""
    local_result = create_empty_object_class_dict([])

    for i, ts_nanoseconds in chunk:
        if ts_nanoseconds in ts_annotation_data:
            # load lidar data
            lidar_file_info = timesync_content['middle_lidar'][i]
            lidar_file_path = os.path.join(
                data_path, 'middle_lidar', str(lidar_file_info[0]) + lidar_file_info[1]
            )
            lidar_data = read_extended_point_cloud_format_npz(lidar_file_path)  # xyz, intensity, timestamp

            for track in ts_annotation_data[ts_nanoseconds]:
                box_corners_3d = annotation_to_corners_3d(track)
                points_in_box = points_in_3d_box(lidar_data[:, :3], box_corners_3d)
                local_result[track['object_type']].append(points_in_box)

    return local_result


def prepare_points_per_object(timesync_content, annotation_data, data_path):
    """Parallelized version of prepare_points_per_object."""
    # Convert annotation data
    ts_annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)
    timestamps_nanoseconds = timesync_content['timestamp_nanoseconds']

    # Number of chunks = number of CPU cores
    num_cores = multiprocessing.cpu_count()

    # Split timestamps evenly into chunks
    indices = list(enumerate(timestamps_nanoseconds))
    # chunk_size = int(np.ceil(len(indices) / num_cores))
    # chunks = [indices[i:i + chunk_size] for i in range(0, len(indices), chunk_size)]
    chunk_size = 100  # fixed chunk size
    chunks = [indices[i:i + chunk_size] for i in range(0, len(indices), chunk_size)]

    # Run chunks in parallel
    results = []
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [
            executor.submit(_process_timestamp_chunk, chunk, timesync_content, ts_annotation_data, data_path)
            for chunk in chunks
        ]

        for f in tqdm.tqdm(as_completed(futures), total=len(futures),
                           desc="Preparing data for range box distribution plot (parallel)"):
            results.append(f.result())

    # Merge results from all workers
    object_lidar_points_inside_box = create_empty_object_class_dict([])
    for res in results:
        for obj_type, values in res.items():
            object_lidar_points_inside_box[obj_type].extend(values)

    return object_lidar_points_inside_box


def plot_points_per_object(plot_content, plot_names, text_colors, save_paths: list, figsize=(8, 4)):
    plot_avg_per_class(
        plot_content, plot_names, text_colors, save_paths,
        y_label='Avg. points in 3D boxes',
        figsize=figsize,
        use_thousands_formatter=True,
    )



if __name__ == '__main__':
    path = "$HIGHWAY_RAW_ROOT/additional_tracks"
    bag_descriptions = ['construction_day', 'construction_night']
    corresponding_names_for_plot = ['Day', 'Dusk']

    seq_dirs = [os.path.join(path, bd) for bd in bag_descriptions]
    timesync_contents, corresponding_annotation_data = load_sequences(seq_dirs)
    bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY[n] for n in corresponding_names_for_plot]

    # PREPARE DATA FOR PLOT
    plot_content = [
        prepare_points_per_object(timesync_content, annotation_data, seq_dir)
        for timesync_content, annotation_data, seq_dir in zip(timesync_contents, corresponding_annotation_data, seq_dirs)
    ]
    for obj_type in plot_content:
        for obj, values in obj_type.items():
            print(f"{obj}: {len(values)} instances with >0 points, average: {np.mean(values) if len(values) > 0 else 0}")

    plot_points_per_object(
        plot_content,
        corresponding_names_for_plot,
        bar_colors,
        [os.path.join(OUT_DIR, 'points_per_class.pdf'), os.path.join(OUT_DIR, 'points_per_class.svg')],
    )
