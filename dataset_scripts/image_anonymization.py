# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os

from utils.common import read_timesync_file, load_calibration_file
from utils.camera import load_image, undistorted_to_distorted_points
from utils.anonymization import read_anonymization_file, gaussian_blur

import cv2


def find_anonymization_and_image(anonymization_path, image_path):
    img = load_image(image_path)
    anonymization_content = read_anonymization_file(anonymization_path)

    return img, anonymization_content


if __name__ == '__main__':
    data_folder = r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_day_1706'
    anonymization_folder = r'$HIGHWAY_RAW_ROOT/rosbags_annotation/anonymization/di_day'
    out_folder = r'test_anonymization'

    calibration_data = load_calibration_file(os.path.join(data_folder, 'calibration.json'))

    os.makedirs(out_folder, exist_ok=True)

    for cam_name in os.listdir(anonymization_folder):
        anonymization_cam_folder = os.path.join(anonymization_folder, cam_name)
        if not os.path.isdir(anonymization_cam_folder):
            continue

        cam_data_folder = os.path.join(data_folder, cam_name)
        os.makedirs(cam_data_folder, exist_ok=True)

        anonymized_cam_folder = os.path.join(out_folder, cam_name)
        os.makedirs(anonymized_cam_folder, exist_ok=True)
        
        for filename in os.listdir(anonymization_cam_folder):
            if not filename.endswith('.json'):
                continue

            _filename = filename[:-5]

            anonymization_file_path = os.path.join(anonymization_cam_folder, filename)
            cam_file_path = os.path.join(cam_data_folder, _filename + '.jpg')

            img, anonymization_content = find_anonymization_and_image(anonymization_file_path, cam_file_path)

            # img = undistort_function(img)
            # Transform coordinates to distorted image (from undistorted coordinates to distorted coordinates)
            for anonym_row in anonymization_content:
                anonym_row['position'] = undistorted_to_distorted_points(anonym_row['position'], calibration_data['cameras'][cam_name])
        
            blurred_image = gaussian_blur(img, anonymization_content)

            cv2.imwrite(os.path.join(anonymized_cam_folder, f'{_filename}.jpg'), img)
            cv2.imwrite(os.path.join(anonymized_cam_folder, f'{_filename}_anonym.jpg'), blurred_image)