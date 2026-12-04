# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from utils.annotations import load_annotation_data


def read_dimensions(annotations):
    """
    Returns:
        object_container = {
            obj_type: [
                {
                    "track_id": <int>,
                    "dimensions": np.array([l, w, h])
                },
                ...
            ]
        }
    """
    object_container = dict()

    for annotation in annotations:
        for track in annotation['tracks']:
            obj_type = track['object_type']
            track_id = track['track_id']
            dimensions = np.array(track['dimensions'])

            # Average dimensions across frames of this track
            dimensions = np.mean(dimensions, axis=0)

            if obj_type not in object_container:
                object_container[obj_type] = []

            object_container[obj_type].append({
                "track_id": track_id,
                "dimensions": dimensions
            })

    return object_container


if __name__ == '__main__':
    corresponding_annotation_files = [
        r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_day_1706.json',
        r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_dusk_2506.json',
        r'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/di_night_2506.json'
    ]

    # Load annotation files
    corresponding_annotation_data = [
        load_annotation_data(f) for f in corresponding_annotation_files
    ]

    # Read and store track objects
    all_dimensions = read_dimensions(corresponding_annotation_data)

    # Compute statistical summaries
    mean_dimensions = {
        k: np.mean([obj["dimensions"] for obj in all_dimensions[k]], axis=0)
        for k in all_dimensions
    }

    std_dimensions = {
        k: np.std([obj["dimensions"] for obj in all_dimensions[k]], axis=0)
        for k in all_dimensions
    }

    tracking_ids = {k: len(all_dimensions[k]) for k in all_dimensions}

    print('Mean dimensions:', mean_dimensions)
    print('Std dimensions:', std_dimensions)
    print('Tracking IDs:', tracking_ids)
    print("\n=== OUTLIERS (≥ 2 STD AWAY) ===\n")

    # Detect outliers
    outliers = []

    for obj_type in all_dimensions:
        # Stack all dimension vectors for this type
        data = np.array([obj["dimensions"] for obj in all_dimensions[obj_type]])

        mean = mean_dimensions[obj_type]
        std = std_dimensions[obj_type]

        # Mask for rows where ANY dimension is ≥ 2 std away
        mask = np.any(np.abs(data - mean) >= 2 * std, axis=1)

        timestamps = np.where(mask)[0]

        # Create outlier records
        for t in timestamps:
            entry = all_dimensions[obj_type][t]
            outliers.append({
                "object_type": obj_type,
                "track_id": entry["track_id"],
                "timestamp": int(t),
                "dimensions": entry["dimensions"].tolist()
            })

    # Print results
    for o in outliers:
        print(
            f"Object Type: {o['object_type']}, "
            f"Track ID: {o['track_id']}, "
            f"Timestamp: {o['timestamp']}, "
            f"Dimensions: {o['dimensions']}"
        )
