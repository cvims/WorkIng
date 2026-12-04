# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import pandas as pd
import tqdm

from statistic.figure_utils import OBJECT_CLASSES_ORDERED
from statistic.table_stats import prepare_annotation_stats, build_stats_dataframe, prepare_avg_points


def find_carla_annotation(scenario_dir):
    """Return the annotation JSON path for a CARLA scenario directory.

    CARLA annotation files are named after their parent directory
    (e.g. <scenario_dir>/<dir_name>.json) rather than annotations.json.
    """
    name = os.path.basename(os.path.normpath(scenario_dir))
    return os.path.join(scenario_dir, f'{name}.json')


def _carla_scenario_dirs(base_dir):
    """Sorted list of scenario subdirectories that have an annotation file."""
    return sorted(
        d for d in (
            os.path.join(base_dir, name)
            for name in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, name))
        )
        if os.path.exists(find_carla_annotation(d))
    )


def load_all_carla_stats(base_dir):
    """Load and compute annotation stats for every scenario under base_dir.

    Args:
        base_dir: root CARLA directory containing per-scenario subdirectories.

    Returns:
        list of stats dicts, one per scenario (from prepare_annotation_stats).
        Scenarios whose annotation file is missing are silently skipped.
    """
    from utils.annotations import load_annotation_data

    stats_list = []
    for scenario_dir in tqdm.tqdm(_carla_scenario_dirs(base_dir),
                                   desc='Loading CARLA scenarios'):
        ann_path = find_carla_annotation(scenario_dir)
        stats_list.append(prepare_annotation_stats(load_annotation_data(ann_path)))

    return stats_list


def accumulate_stats(stats_list):
    """Merge per-scenario stats dicts into a single accumulated entry.

    - BBoxes and Tracks are summed directly.
    - avg_frames is a track-count-weighted mean across all scenarios, so that
      scenarios with more tracks contribute proportionally.

    Args:
        stats_list: list of dicts as returned by prepare_annotation_stats.

    Returns:
        Single stats dict with the same {class: {bboxes, tracks, avg_frames}} structure.
    """
    totals = {
        cls: {'bboxes': 0, 'tracks': 0, 'weighted_frames': 0.0}
        for cls in OBJECT_CLASSES_ORDERED
    }

    for stats in stats_list:
        for cls in OBJECT_CLASSES_ORDERED:
            s = stats[cls]
            totals[cls]['bboxes'] += s['bboxes']
            totals[cls]['tracks'] += s['tracks']
            totals[cls]['weighted_frames'] += s['avg_frames'] * s['tracks']

    result = {}
    for cls in OBJECT_CLASSES_ORDERED:
        t = totals[cls]
        result[cls] = {
            'bboxes': t['bboxes'],
            'tracks': t['tracks'],
            'avg_frames': t['weighted_frames'] / t['tracks'] if t['tracks'] > 0 else 0.0,
        }
    return result


def accumulate_avg_points(stats_list, avg_points_list):
    """Compute bbox-count-weighted average LiDAR point density across scenarios.

    Args:
        stats_list: list of stats dicts (bbox counts are used as weights).
        avg_points_list: list of {class: float} dicts (avg points per bbox,
                         one dict per scenario from prepare_avg_points).

    Returns:
        dict {class: float} of grand-average LiDAR points per bbox.
    """
    weighted = {cls: 0.0 for cls in OBJECT_CLASSES_ORDERED}
    total_bboxes = {cls: 0 for cls in OBJECT_CLASSES_ORDERED}

    for stats, avg_pts in zip(stats_list, avg_points_list):
        for cls in OBJECT_CLASSES_ORDERED:
            n = stats[cls]['bboxes']
            weighted[cls] += avg_pts.get(cls, 0.0) * n
            total_bboxes[cls] += n

    return {
        cls: weighted[cls] / total_bboxes[cls] if total_bboxes[cls] > 0 else 0.0
        for cls in OBJECT_CLASSES_ORDERED
    }


def prepare_carla_avg_points(base_dir, stats_list, max_workers=None):
    """Compute grand-average LiDAR points per bbox across all CARLA scenarios.

    Delegates to prepare_avg_points (single pool, scenario-level parallelism)
    and then merges the per-scenario results with bbox-count weighting.

    Args:
        base_dir: root CARLA directory.
        stats_list: list returned by load_all_carla_stats (used for bbox-count
                    weighting; must correspond to the same scenarios).
        max_workers: parallel workers passed to prepare_avg_points.

    Returns:
        dict {class_name: float} — grand average LiDAR points per bbox,
        directly usable as the single avg_points_per_scenario entry for
        build_stats_dataframe when displaying all CARLA data as one row.
    """
    scenario_dirs = _carla_scenario_dirs(base_dir)
    annotation_paths = [find_carla_annotation(d) for d in scenario_dirs]

    per_scenario_avgs = prepare_avg_points(scenario_dirs, annotation_paths, max_workers)
    return accumulate_avg_points(stats_list, per_scenario_avgs)


if __name__ == '__main__':
    CARLA_BASE = '$CARLA_DATASET_ROOT/converted'

    # ---- fast metrics: BBoxes, Tracks, Frames ----
    stats_list = load_all_carla_stats(CARLA_BASE)
    print(f'Loaded {len(stats_list)} CARLA scenarios.')

    carla_stats = accumulate_stats(stats_list)

    # ---- LiDAR Points — comment out if not needed ----
    carla_avg_pts = prepare_carla_avg_points(CARLA_BASE, stats_list)

    df = build_stats_dataframe([carla_stats], ['CARLA'],
                               avg_points_per_scenario=[carla_avg_pts])
    print(df.to_string(index=False))
