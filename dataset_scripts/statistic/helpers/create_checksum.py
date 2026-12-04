# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import hashlib

def checksum(file_path, algorithm="sha256"):
    hash_func = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)
    return hash_func.hexdigest()


if __name__ == '__main__':
    file_path = "$HIGHWAY_RAW_ROOT/rosbags_annotation/bags/di_day_1706.bag"
    print("SHA-256:", checksum(file_path, "sha256"))
    print("MD5:", checksum(file_path, "md5"))
