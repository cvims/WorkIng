# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import tqdm

from statistic.figure_utils import OBJECT_CLASSES_ORDERED, object_class_name_converter, load_sequences


def prepare_annotation_stats(annotation_data):
    """Compute BBoxes, Tracks, and avg Frames per class in one pass over annotation tracks.

    Does not require timesync or LiDAR data.

    Args:
        annotation_data: annotation dict with a 'tracks' list, where each track has
                         'object_type', 'timestamps', and 'positions'.

    Returns:
        dict: {class_name: {'bboxes': int, 'tracks': int, 'avg_frames': float}}
    """
    counts = {cls: {'bboxes': 0, 'tracks': 0, 'frame_lengths': []} for cls in OBJECT_CLASSES_ORDERED}

    for track in annotation_data['tracks']:
        try:
            cls = object_class_name_converter(track['object_type'])
        except (ValueError, KeyError):
            continue
        n_frames = len(track['timestamps'])
        counts[cls]['bboxes'] += n_frames
        counts[cls]['tracks'] += 1
        counts[cls]['frame_lengths'].append(n_frames)

    stats = {}
    for cls in OBJECT_CLASSES_ORDERED:
        lengths = counts[cls]['frame_lengths']
        stats[cls] = {
            'bboxes': counts[cls]['bboxes'],
            'tracks': counts[cls]['tracks'],
            'avg_frames': float(np.mean(lengths)) if lengths else 0.0,
        }
    return stats


def build_stats_dataframe(
    scenario_stats,
    scenario_names,
    avg_points_per_scenario=None,
    drop_zeros=True,
):
    """Assemble per-scenario annotation statistics into a flat pandas DataFrame.

    Args:
        scenario_stats: list of dicts returned by prepare_annotation_stats,
                        one dict per scenario.
        scenario_names: list of scenario label strings (e.g. ['Day', 'Night']).
        avg_points_per_scenario: optional list of {class_name: float} dicts giving
                                 the average LiDAR point count per bounding box.
                                 Compute from prepare_avg_points:
                                     prepare_avg_points(seq_dirs)
        drop_zeros: if True (default), drop rows where BBoxes == 0.

    Returns:
        pd.DataFrame with columns [Class, Scenario, BBoxes, Tracks, Frames, Points].
        Points is NaN when avg_points_per_scenario is not provided.
    """
    rows = []
    for stats, name in zip(scenario_stats, scenario_names):
        avg_pts = (avg_points_per_scenario[scenario_names.index(name)]
                   if avg_points_per_scenario is not None else {})
        for cls in OBJECT_CLASSES_ORDERED:
            s = stats[cls]
            rows.append({
                'Class': cls,
                'Scenario': name,
                'BBoxes': s['bboxes'],
                'Tracks': s['tracks'],
                'Frames': round(s['avg_frames'], 1),
                'Points': round(avg_pts[cls]) if cls in avg_pts else None,
            })

    df = pd.DataFrame(rows)

    if drop_zeros:
        df = df[df['BBoxes'] > 0].reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# LiDAR point computation (parallel, scenario-level)
# ---------------------------------------------------------------------------

def _load_xyz_float32(lidar_path):
    """Load only xyz from an npz point cloud, returned as (N, 3) float32.

    Skips intensity and timestamp arrays (~40 % less decompression).
    Converting to float32 before stacking avoids a float64 intermediate
    and halves working memory in the sphere / OBB pipeline.
    """
    with np.load(lidar_path) as data:
        x = data['x'].astype(np.float32)
        y = data['y'].astype(np.float32)
        z = data['z'].astype(np.float32)
    return np.stack([x, y, z], axis=1)


def _batch_count_points_in_boxes(pts, box_data):
    """Count LiDAR points inside each bounding box for one frame.

    Sphere pre-filter is computed in one batched pass over all M boxes rather
    than M separate scans. Uses the identity

        ||pt - c||² = ||pt||² - 2(pt·c) + ||c||²

    so the dominant O(N×M) term is a single BLAS SGEMM (pts @ centers.T),
    loading pts from cache exactly once regardless of M.

    After the sphere filter, only the surviving K << N candidates per box
    are tested against the full oriented bounding box (OBB).

    Args:
        pts: (N, 3) float32 point cloud for the current frame.
        box_data: list of (cls_str, corners) tuples where corners is (8, 3)
                  float32 — caller is responsible for parsing annotations.

    Returns:
        list of (cls, count) pairs in the same order as box_data.
    """
    if not box_data:
        return []

    M = len(box_data)
    all_corners = np.stack([c for _, c in box_data])   # (M, 8, 3)

    centers = all_corners.mean(axis=1)                  # (M, 3)
    radii_sq = ((all_corners - centers[:, None, :]) ** 2).sum(axis=2).max(axis=1)  # (M,)

    # Batched sphere filter — single BLAS call for the O(N×M) term.
    pts_norm_sq    = (pts * pts).sum(axis=1)            # (N,)
    center_norm_sq = (centers * centers).sum(axis=1)    # (M,)
    dists_sq = (pts_norm_sq[:, None]
                - 2.0 * (pts @ centers.T)
                + center_norm_sq[None, :])              # (N, M)
    in_sphere = dists_sq <= radii_sq[None, :]           # (N, M) bool

    results = []
    for m, (cls, corners) in enumerate(box_data):
        candidates = pts[in_sphere[:, m]] - centers[m]  # (K, 3)

        if len(candidates) == 0:
            results.append((cls, 0))
            continue

        edges = np.stack([
            corners[3] - corners[0],  # length (x)
            corners[1] - corners[0],  # width  (y)
            corners[4] - corners[0],  # height (z)
        ])
        half_lengths = (0.5 * np.linalg.norm(edges, axis=1)).astype(np.float32)
        if not np.all(np.isfinite(half_lengths)) or np.any(half_lengths <= 0):
            results.append((cls, 0))
            continue
        axes = (edges / (2 * half_lengths[:, None])).astype(np.float32)

        proj = candidates @ axes.T
        results.append((cls, int(np.all(np.abs(proj) <= half_lengths, axis=1).sum())))

    return results


def _compute_scenario_points(scenario_dir, annotation_path=None):
    """Subprocess worker: compute per-bbox LiDAR point counts for one scenario.

    Utils imports are local so this function works cleanly in a subprocess;
    module-level sys.path setup in table_stats.py ensures they resolve.

    Args:
        scenario_dir: path to a scenario directory.
        annotation_path: path to annotation JSON. Defaults to
                         <scenario_dir>/annotations.json.

    Returns:
        dict {class_name: [int, ...]} — one count per bbox instance across
        all annotated frames in the scenario.
    """
    from utils.common import read_timesync_file
    from utils.annotations import (load_annotation_data,
                                   convert_labels_from_tracks_wise_to_timestamp_wise)
    from utils.video import annotation_to_corners_3d

    if annotation_path is None:
        annotation_path = os.path.join(scenario_dir, 'annotations.json')

    result = {cls: [] for cls in OBJECT_CLASSES_ORDERED}

    timesync_path = os.path.join(scenario_dir, 'timesync_info.csv')
    if not os.path.exists(annotation_path) or not os.path.exists(timesync_path):
        return result

    try:
        timesync = read_timesync_file(timesync_path)
        annotation_data = load_annotation_data(annotation_path)
    except Exception:
        return result

    ts_annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)
    timestamps = timesync['timestamp_nanoseconds']
    lidar_entries = timesync['middle_lidar']

    for i, ts_ns in enumerate(timestamps):
        if ts_ns not in ts_annotation_data:
            continue
        lidar_info = lidar_entries[i]
        lidar_path = os.path.join(scenario_dir, 'middle_lidar',
                                  str(lidar_info[0]) + lidar_info[1])
        try:
            pts = _load_xyz_float32(lidar_path)
        except Exception:
            continue

        # Parse all annotations for this frame before entering the batch function
        # (annotation_to_corners_3d is a local import here, unavailable at module level)
        box_data = []
        for ann in ts_annotation_data[ts_ns]:
            try:
                cls = object_class_name_converter(ann['object_type'])
            except (ValueError, KeyError):
                continue
            corners = np.asarray(annotation_to_corners_3d(ann), dtype=np.float32)
            box_data.append((cls, corners))

        for cls, count in _batch_count_points_in_boxes(pts, box_data):
            result[cls].append(count)

    return result


def prepare_avg_points(scenario_dirs, annotation_paths=None, max_workers=None):
    """Compute average LiDAR points per bbox for each scenario.

    Uses a single ProcessPoolExecutor with scenario-level parallelism: one
    worker per scenario directory. This avoids repeated pool creation and
    keeps all cores busy across the full workload.

    Args:
        scenario_dirs: list of scenario directory paths.
        annotation_paths: optional list of annotation JSON paths (one per entry
                          in scenario_dirs). If None, each scenario's
                          annotations.json is used (standard vehicle dataset).
        max_workers: parallel workers (default: os.cpu_count()).

    Returns:
        list[dict[str, float]] — per-scenario average LiDAR points per bbox,
        in the same order as scenario_dirs. Directly usable as the
        avg_points_per_scenario argument of build_stats_dataframe.
    """
    if max_workers is None:
        max_workers = multiprocessing.cpu_count()

    if annotation_paths is None:
        annotation_paths = [None] * len(scenario_dirs)

    # per-scenario raw point-count lists, indexed by position in scenario_dirs
    raw_counts = [{cls: [] for cls in OBJECT_CLASSES_ORDERED}
                  for _ in scenario_dirs]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_compute_scenario_points, d, ann): i
            for i, (d, ann) in enumerate(zip(scenario_dirs, annotation_paths))
        }
        for future in tqdm.tqdm(as_completed(futures), total=len(futures),
                                desc='LiDAR point computation'):
            idx = futures[future]
            try:
                for cls, counts in future.result().items():
                    raw_counts[idx][cls].extend(counts)
            except Exception as e:
                print(f'  Warning: scenario {scenario_dirs[idx]!r} failed: {e}')

    return [
        {cls: float(np.mean(v)) if v else 0.0 for cls, v in raw.items()}
        for raw in raw_counts
    ]


if __name__ == '__main__':
    # --- configure sequences here ---
    root = "$HIGHWAY_DATASET_ROOT/rosbags_converted"
    scenario_names = ["Day", "Night"]
    seq_dirs = [os.path.join(root, name.lower()) for name in scenario_names]

    _, annotation_data = load_sequences(seq_dirs)

    # Fast metrics: BBoxes, Tracks, Frames
    stats = [prepare_annotation_stats(ann) for ann in annotation_data]

    # LiDAR Points — comment out if not needed (heavy: reads all point cloud files)
    avg_pts = prepare_avg_points(seq_dirs)

    df = build_stats_dataframe(stats, scenario_names, avg_pts)
    print(df.to_string(index=False))
