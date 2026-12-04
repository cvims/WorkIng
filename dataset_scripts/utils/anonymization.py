# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import json

import cv2
import numpy as np


def gaussian_blur(image, entries, kernel_size=(75, 75), coordinate_transformation=None):
    if type(image) != np.ndarray:
        image = np.asarray(image, copy=True)
    else:
        image = np.copy(image)

    blurred_image = cv2.GaussianBlur(image, kernel_size, 0)

    for shape in entries:
        polygon = shape['position']

        # create a mask for the polygon
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)

        # apply Gaussian blur to the masked region
        image[mask == 255] = blurred_image[mask == 255]

    return image


def read_anonymization_file(path):
    with open(path, 'r') as f:
        anonymization_content = json.load(f)
    
    return anonymization_content