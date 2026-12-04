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


if __name__ == '__main__':
    bag_descriptions = [
        'di_day_1706',
        'di_dusk_2506',
        'di_night_2506'
    ]

    for bag_description in bag_descriptions:
        data_path = rf'$HIGHWAY_RAW_ROOT/rosbags_converted/{bag_description}'
        timesync_file_path = os.path.join(data_path, 'timesync_info.csv')

        timesync_content = read_timesync_file(timesync_file_path)

        ts_length = len(timesync_content['vehicle_state'])

        print(f'{bag_description} annotated timestamps count:', ts_length)
