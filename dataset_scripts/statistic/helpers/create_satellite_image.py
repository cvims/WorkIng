# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import cv2
import numpy as np

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point


def get_satellite_image(gps_coordintes, img_h, img_w, out_path=None):
    """
    :param gps_coordinates: list of 4 tuples containing (lon, lat) information of the image edges
    """
    gdf = gpd.GeoDataFrame(geometry=[Point(lon, lat) for lon, lat in gps_coordintes], crs="EPSG:4326")

    # Reproject to Web Mercator
    gdf_merc = gdf.to_crs(epsg=3857)
    x_min, y_min, x_max, y_max = gdf_merc.total_bounds

    # Create figure at exact pixel size
    dpi = 100
    fig = plt.figure(figsize=(img_w / dpi, img_h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    # --- Adjust aspect ratio to match image size ---
    target_aspect = img_h / img_w
    bbox_width = x_max - x_min
    bbox_height = y_max - y_min
    bbox_aspect = bbox_height / bbox_width

    if bbox_aspect > target_aspect:
        new_width = bbox_height / target_aspect
        x_center = (x_min + x_max) / 2
        x_min = x_center - new_width / 2
        x_max = x_center + new_width / 2
    else:
        new_height = bbox_width * target_aspect
        y_center = (y_min + y_max) / 2
        y_min = y_center - new_height / 2
        y_max = y_center + new_height / 2

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal', adjustable='box')

    # Dummy plot for contextily
    gdf_merc.plot(ax=ax, color='none')

    # Add satellite basemap
    ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery, zoom=18)

    # Draw the figure to a NumPy array
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    img = img[:, :, [1, 2, 3, 0]][:,:,:3][:, :, ::-1]

    if out_path:
        cv2.imwrite(out_path, img)

    plt.close(fig)

    return img



if __name__ == '__main__':
    # list including 4 tuples (lon, lat) of the image corners
    # GPS_COORDINATES = [
    #     (11.431104, 48.767033),
    #     (11.431501, 48.766008),
    #     (11.432145, 48.766213),
    #     (11.431566, 48.767118,),
    # ]

    # GPS_COORDINATES = [
    #     (11.4342, 48.7714),
    #     (11.4365, 48.7715),
    #     (11.4367, 48.7704),
    #     (11.4343, 48.7703),
    # ]

    GPS_COORDINATES = [
        (11.4340, 48.7709),
        (11.4360, 48.7717),
        (11.4368, 48.7707),
        (11.4350, 48.7698),
    ]

    out_path = 'satellite_image_crop.png'

    IMG_H = 1000
    IMG_W = 1000

    sat_image = get_satellite_image(GPS_COORDINATES, img_h=IMG_H, img_w=IMG_W, out_path=out_path)
    # sat_image[:,:,:3] = sat_image[:,:,:3][:, :, ::-1]

