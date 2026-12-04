# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np

from utils.adma import load_adma_file_data

from statistic.figure_utils import DRIVING_COLOR_PALETTE_PRIMARY, OUT_DIR, OBJECT_CLASSES_ORDERED, apply_latex_style, plot_avg_per_class, load_sequences

font_size = 20
apply_latex_style(font_size)


from scipy.interpolate import interp1d


def split_consecutive_segments(timestamps, timesync_content):
    """
    Split track timestamps into continuous segments where timestamps are consecutive
    according to the reference timesync timeline.

    Args:
        timestamps: np.array of track timestamps
        timesync_content: dict with 'timestamp_nanoseconds' (reference timeline)

    Returns:
        List of np.arrays, each array is a consecutive segment
    """
    ref_ts = np.array(timesync_content['timestamp_nanoseconds'], dtype=np.float64)
    ts_to_idx = {ts: i for i, ts in enumerate(ref_ts)}

    segments = []
    start_idx = 0

    for i in range(1, len(timestamps)):
        # Check if both timestamps exist in reference
        if timestamps[i-1] not in ts_to_idx or timestamps[i] not in ts_to_idx:
            # If a timestamp is missing, split here
            segments.append(timestamps[start_idx:i])
            start_idx = i
            continue

        # Check if consecutive in reference
        prev_idx = ts_to_idx[timestamps[i-1]]
        curr_idx = ts_to_idx[timestamps[i]]
        if curr_idx != prev_idx + 1:
            # Non-consecutive → split here
            segments.append(timestamps[start_idx:i])
            start_idx = i

    # Append last segment
    segments.append(timestamps[start_idx:])

    return segments


def prepare_track_lengths(annotation_data, adma_path, timesync_content):
    """
    Compute per-track cumulative distance (in meters) for each object class.
    Uses interpolated ADMA ego data and yaw-based world transformation.

    Args:
        annotation_data: dict containing 'tracks' (list of per-object track dicts)
        adma_path: path to folder with ADMA files (each <timestamp>.txt)
        timesync_content: dict with 'timestamp_nanoseconds' and 'vehicle_state' mapping

    Returns:
        dict: {object_class: [list of distances per track]}
    """

    class_container = {k: [] for k in OBJECT_CLASSES_ORDERED}

    # --- 1. Build fast lookup for timesync timestamps ---
    ts_to_index = {ts: i for i, ts in enumerate(timesync_content['timestamp_nanoseconds'])}

    # --- 2. Preload all ADMA data once ---
    adma_cache = {}
    adma_timestamps = []
    adma_x, adma_y, adma_yaw = [], [], []

    for entry in timesync_content['vehicle_state']:
        adma_ts = entry[0]
        if adma_ts not in adma_cache:
            data = load_adma_file_data(os.path.join(adma_path, f"{adma_ts}.json"))
            adma_cache[adma_ts] = data
            adma_timestamps.append(adma_ts)
            adma_x.append(data['ins_pos_rel_x'])
            adma_y.append(data['ins_pos_rel_y'])
            adma_yaw.append(data['ins_yaw'])

    adma_timestamps = np.array(adma_timestamps, dtype=np.float64)
    y_adma = np.array(adma_x, dtype=np.float64)
    x_adma = -np.array(adma_y, dtype=np.float64)
    adma_yaw = np.array(adma_yaw, dtype=np.float64)

    # --- 3. Create interpolators (ADMA → continuous functions) ---
    f_x = interp1d(adma_timestamps, x_adma, kind='linear', fill_value='extrapolate')
    f_y = interp1d(adma_timestamps, y_adma, kind='linear', fill_value='extrapolate')
    f_yaw = interp1d(adma_timestamps, adma_yaw, kind='linear', fill_value='extrapolate')

    # --- 4. Loop through all tracks ---
    id_counter = {}
    for track in annotation_data['tracks']:
        obj_type = track['object_type']
        timestamps = np.array(track['timestamps'], dtype=np.float64)
        positions = np.array(track['positions'], dtype=np.float64)

        if len(timestamps) < 2:
            class_container[obj_type].append(0.0)
            continue

        ts_segments = split_consecutive_segments(timestamps, timesync_content)

        if obj_type not in id_counter:
            id_counter[obj_type] = [len(timestamps)]
        else:
            id_counter[obj_type].append(len(timestamps))
            
        pos_counter = 0
        for ts_cons_timestamps in ts_segments:
            if len(ts_cons_timestamps) < 2:
                continue
            # --- 5. Interpolate ADMA pose for these timestamps ---
            ego_x = f_x(ts_cons_timestamps)
            ego_y = f_y(ts_cons_timestamps)
            ego_yaw = f_yaw(ts_cons_timestamps)

            ts_positions = positions[pos_counter:pos_counter+len(ts_cons_timestamps)]

            # --- 6. Compute world coordinates (apply yaw rotation) ---
            cos_y = np.cos(np.deg2rad(ego_yaw))
            sin_y = np.sin(np.deg2rad(ego_yaw))
            world_x = ego_x + cos_y * ts_positions[:, 0] - sin_y * ts_positions[:, 1]
            world_y = ego_y + sin_y * ts_positions[:, 0] + cos_y * ts_positions[:, 1]
            world_xy = np.stack((world_x, world_y), axis=1)

            # --- 7. Cumulative path length ---
            diffs = np.diff(world_xy, axis=0)
            distances = np.linalg.norm(diffs, axis=1)
            total_distance = distances.sum()

            class_container[obj_type].append(float(total_distance))

            pos_counter += len(ts_cons_timestamps)
    import pprint
    print("object count per class:", {k: len(v) for k, v in id_counter.items()})
    print("average track length per class:", {k: np.mean(v) for k, v in id_counter.items()})
    return class_container


def plot_track_lengths_per_object(plot_content, plot_names, text_colors, save_paths: list, figsize=(8, 4)):
    plot_avg_per_class(
        plot_content, plot_names, text_colors, save_paths,
        y_label='Avg. track length in [m]',
        figsize=figsize,
        use_thousands_formatter=False,
    )



if __name__ == '__main__':
    path = "$HIGHWAY_RAW_ROOT/additional_tracks"
    bag_descriptions = ['construction_day', 'construction_night']
    corresponding_names_for_plot = ['Day', 'Dusk']

    seq_dirs = [os.path.join(path, bd) for bd in bag_descriptions]
    adma_data_paths = [os.path.join(d, 'vehicle_state') for d in seq_dirs]
    timesync_contents, corresponding_annotation_data = load_sequences(seq_dirs)
    bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY[n] for n in corresponding_names_for_plot]

    # PREPARE DATA FOR PLOT
    plot_content = [
        prepare_track_lengths(annotation_data, adma_path, timesync_content)
        for annotation_data, adma_path, timesync_content in zip(corresponding_annotation_data, adma_data_paths, timesync_contents)
    ]

    plot_track_lengths_per_object(
        plot_content,
        corresponding_names_for_plot,
        bar_colors,
        [os.path.join(OUT_DIR, 'track_lengths.pdf'), os.path.join(OUT_DIR, 'track_lengths.svg')]
    )
