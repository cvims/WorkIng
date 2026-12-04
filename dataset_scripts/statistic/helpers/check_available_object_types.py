# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from utils.annotations import load_annotation_data


if __name__ == '__main__':
    bag_descriptions = [
        'di_day_1706',
        'di_dusk_2506',
        'di_night_2506'
    ]


    categories = set()
    for bag_description in bag_descriptions:
        data_path = rf'$HIGHWAY_RAW_ROOT/rosbags_annotation/labels/{bag_description}.json'
    
        # load annotation data
        annotation_data = load_annotation_data(data_path)
        for track in annotation_data['tracks']:
            obj_type = track['object_type']
            categories.add(obj_type)


    print('Available object types:', categories)
