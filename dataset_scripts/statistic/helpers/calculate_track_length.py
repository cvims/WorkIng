# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

### Script for calculating the route length based on ADMA data ###

# We differentiate between route length and track length.


import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from utils.common import read_timesync_file
from utils.adma import load_adma_file_data

import numpy as np
from tqdm import tqdm
from scipy.spatial import cKDTree


def haversine(lat1, lon1, lat2, lon2):
    # radius of Earth in meters
    R = 6371000
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)

    a = np.sin(delta_phi / 2.0)**2 + \
        np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def calculate_driving_distance_from_gps(lats, lons):
    distances = haversine(lats[:-1], lons[:-1], lats[1:], lons[1:])
    return np.sum(distances)


def calculate_track_length(lats, lons, timestamps_secs, dist_thresh=10.0, time_thresh_s=120):
    """
    Fast track length calculation ignoring revisits:
    - Ignores points that are within dist_thresh meters AND more than time_thresh_s later.
    """    
    # Convert lat/lon to local meters using equirectangular approximation
    R = 6371000
    lat0 = np.radians(lats[0])
    xs = R * np.radians(lons - lons[0]) * np.cos(lat0)
    ys = R * np.radians(lats - lats[0])
    points = np.column_stack((xs, ys))
    
    # Initialize track length
    track_length = 0.0
    last_idx = 0
    visited_tree_points = [points[0]]
    visited_times = [timestamps_secs[0]]
    tree = cKDTree(np.array(visited_tree_points))
    
    for i in tqdm(range(1, len(points)), total=len(points), desc='Calculating track length without overlaps.'):
        point = points[i]
        t = timestamps_secs[i]
        # Query previous visited points within distance threshold
        idxs = tree.query_ball_point(point, r=dist_thresh)
        ignore = False
        for idx in idxs:
            if t - visited_times[idx] >= time_thresh_s:
                ignore = True
                break
        if not ignore:
            # Add segment distance
            d_segment = np.linalg.norm(point - points[i-1])
            track_length += d_segment
            # Add this point to the KD-tree
            visited_tree_points.append(point)
            visited_times.append(t)
            tree = cKDTree(np.array(visited_tree_points))
    
    return track_length


def load_adma_contents(timesync_file_path):
    # load timesync file
    timesync_content = read_timesync_file(timesync_file_path)

    # adma file paths
    adma_values = timesync_content['vehicle_state']
    print('Loading ADMA data...')
    adma_content = [load_adma_file_data(os.path.join(data_path, 'vehicle_state', str(adma_tp[0]) + adma_tp[1])) for adma_tp in adma_values]
    print('Loading ADMA data completed.')

    return adma_content


if __name__ == '__main__':
    bag_descriptions = [
        'construction_day',
        'construction_night',
    ]
    
    path = "$HIGHWAY_RAW_ROOT/additional_tracks"
    for bag_description in bag_descriptions:
        data_path = rf'{path}/{bag_description}'
        timesync_file_path = os.path.join(data_path, 'timesync_info.csv')

        adma_contents = load_adma_contents(timesync_file_path)

        lats = np.array([c['ins_lat_abs'] for c in adma_contents])
        lons = np.array([c['ins_long_abs'] for c in adma_contents])

        timestamps = np.array([c['timestamp'] for c in adma_contents])

        driving_length = calculate_driving_distance_from_gps(lats, lons)

        track_length = calculate_track_length(
            lats, lons, timestamps_secs=timestamps,
            dist_thresh=10, time_thresh_s=120
        )

        print(f'For bag: {bag_description}')
        print(f'Driving length: {float(driving_length)} meters')
        print(f'Track length: {float(track_length)} meters')
