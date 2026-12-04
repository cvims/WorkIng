# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import json
from utils.common import utc_string_to_rostime, rostime_to_float


def load_adma_file_data(adma_file_path):
    with open(adma_file_path, 'r') as file:
        data = json.load(file)

    return data
