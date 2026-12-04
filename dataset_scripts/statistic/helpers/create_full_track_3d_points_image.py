# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from utils.common import read_timesync_file
from utils.adma import load_adma_file_data
from utils.lidar import read_extended_point_cloud_format_npz

import cv2
import numpy as np
from tqdm import tqdm
import open3d as o3d
from matplotlib import colormaps


import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Point
from pyproj import Transformer


def pad_bbox_latlon_with_meters(lat_min, lon_min, lat_max, lon_max, pad_m=200, crs_m="epsg:3857"):
    """
    Expand a lat/lon bbox by pad_m meters on all sides and return new bbox in lat/lon.
    Uses a metric CRS (default Web Mercator epsg:3857).
    """
    # transformer WGS84 -> metric
    to_m = Transformer.from_crs("epsg:4326", crs_m, always_xy=True)
    to_ll = Transformer.from_crs(crs_m, "epsg:4326", always_xy=True)

    # transform corners to meters (x,y)
    x_min_m, y_min_m = to_m.transform(lon_min, lat_min)
    x_max_m, y_max_m = to_m.transform(lon_max, lat_max)

    # expand in meters
    x_min_m -= pad_m / 2
    x_max_m += pad_m / 2
    y_min_m -= pad_m / 2
    y_max_m += pad_m / 2

    # back to lat/lon
    lon_min_p, lat_min_p = to_ll.transform(x_min_m, y_min_m)
    lon_max_p, lat_max_p = to_ll.transform(x_max_m, y_max_m)

    # return in lat_min, lon_min, lat_max, lon_max order
    return lat_min_p, lon_min_p, lat_max_p, lon_max_p


def get_satellite_image(adma_content, padding_range_meters, img_h, img_w):
    ins_lat_abs = []
    ins_long_abs = []
    for content in adma_content:
        ins_lat_abs.append(content['ins_lat_abs'])
        ins_long_abs.append(content['ins_long_abs'])

    ins_lat_abs = np.array(ins_lat_abs)
    ins_long_abs = np.array(ins_long_abs)

    lat_min, lat_max = np.min(ins_lat_abs), np.max(ins_lat_abs)
    lon_min, lon_max =  np.min(ins_long_abs), np.max(ins_long_abs)

    lat_min_p, lon_min_p, lat_max_p, lon_max_p = pad_bbox_latlon_with_meters(lat_min, lon_min, lat_max, lon_max, pad_m=padding_range_meters)

    print(lat_min_p, lon_min_p, lat_max_p, lon_max_p)

    lats = [lat_min_p, lat_max_p]
    lons = [lon_min_p, lon_max_p]

    gdf = gpd.GeoDataFrame(geometry=[Point(lon, lat) for lon, lat in zip(lons, lats)], crs="EPSG:4326")

    # Reproject to Web Mercator
    gdf_merc = gdf.to_crs(epsg=3857)
    x_min, y_min, x_max, y_max = gdf_merc.total_bounds

    # Create figure at exact pixel size
    dpi = 100
    fig = plt.figure(figsize=(img_w / dpi, img_h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.axis('off')

    # Dummy plot for contextily
    gdf_merc.plot(ax=ax, color='none')

    # Add satellite basemap
    ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery)

    # Draw the figure to a NumPy array
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    img = img[:, :, [1, 2, 3, 0]]

    # Save exact image
    # cv2.imwrite('testsat.jpg', img)

    plt.close(fig)

    return img


def calculate_track_xy_range_from_gps(adma_contents):
    # Extract lat/lon
    lats = np.array([c['ins_lat_abs'] for c in adma_contents])
    lons = np.array([c['ins_long_abs'] for c in adma_contents])

    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(geometry=[Point(lon, lat) for lon, lat in zip(lons, lats)], crs="EPSG:4326")

    # Reproject to metric system (meters)
    gdf_m = gdf.to_crs(epsg=3857)

    # Extract x/y in meters
    coords = np.array([[p.x, p.y] for p in gdf_m.geometry])
    x = coords[:, 0]
    y = coords[:, 1]

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    x_range = x_max - x_min
    y_range = y_max - y_min

    return x_range, y_range, x_max, x_min, y_max, y_min


def calculate_image_resolution(resolution, x_range, y_range, padding_range_meters=250):
    width_pixels = round((x_range / resolution) + (padding_range_meters / resolution))
    height_pixels = round((y_range / resolution) + (padding_range_meters / resolution))

    return (height_pixels, width_pixels)


def fill_bev_img_with_lidar_adma_gps(bev_img, adma_content, lidar_content, resolution, x_min, y_max, padding_range_meters=250):
    """
    Fill BEV image with LiDAR points using GPS-based coordinates in meters.
    """
    img_h, img_w = bev_img.shape[:2]

    # Convert vehicle GPS to meters (Web Mercator EPSG:3857)
    gdf = gpd.GeoDataFrame(geometry=[Point(adma_content['ins_long_abs'], adma_content['ins_lat_abs'])], crs="EPSG:4326")
    gdf_m = gdf.to_crs(epsg=3857)
    adma_x_m, adma_y_m = gdf_m.geometry.x.values[0], gdf_m.geometry.y.values[0]

    padding_pixels = (padding_range_meters / resolution) / 2

    # LiDAR points in vehicle frame
    pcd = lidar_content[:, :3]
    intensities = lidar_content[:, 3]

    # no need for lidar rotation because the map is already rotated

    vehicle_yaw = np.deg2rad(adma_content['ins_yaw'])
    R = np.array([
        [np.cos(vehicle_yaw), -np.sin(vehicle_yaw), 0],
        [np.sin(vehicle_yaw),  np.cos(vehicle_yaw), 0],
        [0,                   0,                   1]
    ])
    pcd_rot = (R @ pcd.T).T

    # Circular range filter
    dist = pcd_rot[:, 0]**2 + pcd_rot[:, 1]**2
    mask = dist < 100**2
    pcd_rot = pcd_rot[mask]
    intensities = intensities[mask]

    # Z filter
    mask_z = pcd_rot[:, 2] < 3
    pcd_rot = pcd_rot[mask_z]
    intensities = intensities[mask_z]

    # Voxel downsample
    pcd_o3d = o3d.geometry.PointCloud()
    pcd_o3d.points = o3d.utility.Vector3dVector(pcd_rot)
    pcd_down = pcd_o3d.voxel_down_sample(voxel_size=resolution)
    pcd = np.asarray(pcd_down.points)

    # Random sampling
    n_sample = min(400, len(pcd))
    random_idx = np.random.choice(len(pcd), size=n_sample, replace=False)
    pcd = pcd[random_idx]
    intensities = intensities[random_idx]

    # Translate LiDAR to global meters (GPS-based)
    pcd_global = pcd + np.array([adma_x_m, adma_y_m, 0])

    # Convert meters to pixel positions
    xy_pixel = np.empty_like(pcd_global[:, :3])
    xy_pixel[:, 0] = (pcd_global[:, 0] - x_min) / resolution + padding_pixels
    xy_pixel[:, 1] = (y_max - pcd_global[:, 1]) / resolution + padding_pixels
    xy_pixel[:, 2] = pcd_global[:, 2]

    xy_pixel[:, 0] = np.clip(xy_pixel[:, 0], 0, img_w-1)
    xy_pixel[:, 1] = np.clip(xy_pixel[:, 1], 0, img_h-1)
    xy_pixel = xy_pixel.astype(np.int32)

    # Apply color map based on intensity
    cmap = colormaps.get_cmap('turbo')
    intensity_colors = (cmap(intensities / 255.0)[:, :3] * 255).astype(np.uint8)

    bev_img[xy_pixel[:, 1], xy_pixel[:, 0], :3] = intensity_colors
    bev_img[xy_pixel[:, 1], xy_pixel[:, 0], 3] = 255


def plot_trajectory_to_global_bev(bev_img, adma_content, resolution, x_min, y_max, padding_range_meters=250):
    padding_pixels = (padding_range_meters / resolution) / 2

    gdf = gpd.GeoDataFrame(geometry=[Point(adma_content['ins_long_abs'], adma_content['ins_lat_abs'])], crs="EPSG:4326")
    gdf_m = gdf.to_crs(epsg=3857)
    adma_x_m, adma_y_m = gdf_m.geometry.x.values[0], gdf_m.geometry.y.values[0]

    adma_x_pixel_pos = round((adma_x_m - x_min) / resolution + padding_pixels)
    adma_y_pixel_pos = round((y_max - adma_y_m) / resolution + padding_pixels)

    # add trajectory
    bev_img[adma_y_pixel_pos-10:adma_y_pixel_pos+10, adma_x_pixel_pos-10:adma_x_pixel_pos+10, :3] = [0, 0, 255]

    bev_img[adma_y_pixel_pos-10:adma_y_pixel_pos+10, adma_x_pixel_pos-10:adma_x_pixel_pos+10, 3] = 255


def reduce_satellite_alpha_at_trajetory(satellite_img, adma_content, resolution, x_min, y_max, padding_range_meters=250):
    padding_pixels = (padding_range_meters / resolution) / 2

    gdf = gpd.GeoDataFrame(geometry=[Point(adma_content['ins_long_abs'], adma_content['ins_lat_abs'])], crs="EPSG:4326")
    gdf_m = gdf.to_crs(epsg=3857)
    adma_x_m, adma_y_m = gdf_m.geometry.x.values[0], gdf_m.geometry.y.values[0]

    adma_x_pixel_pos = (adma_x_m - x_min) / resolution + padding_pixels
    adma_y_pixel_pos = (y_max - adma_y_m) / resolution + padding_pixels

    # Radius in pixels
    radius_px = int(100 / resolution)  # radius static 100m

    # Generate circular mask
    yy, xx = np.ogrid[:satellite_img.shape[0], :satellite_img.shape[1]]
    mask = (xx - adma_x_pixel_pos)**2 + (yy - adma_y_pixel_pos)**2 <= radius_px**2

    # Reduce alpha inside circle
    satellite_img[mask, 3] = (satellite_img[mask, 3].astype(float) * 0.3).astype(np.uint8)

    return satellite_img


def overlay_images(sat_image, bev_img):
    """
    Overlay bev_img (RGB or RGBA) on top of sat_image (RGBA).
    Assumes both have same (H, W).
    """
    # Ensure RGBA
    if sat_image.shape[2] == 3:
        sat_image = np.dstack([sat_image, np.full(sat_image.shape[:2], 255, dtype=np.uint8)])
    if bev_img.shape[2] == 3:
        bev_img = np.dstack([bev_img, np.full(bev_img.shape[:2], 255, dtype=np.uint8)])

    # Split into color + alpha
    sat_rgb, sat_a = sat_image[..., :3], sat_image[..., 3:] / 255.0
    bev_rgb, bev_a = bev_img[..., :3], bev_img[..., 3:] / 255.0

    # Alpha blending: out = bev * alpha + sat * (1 - alpha)
    out_rgb = (bev_rgb * bev_a + sat_rgb * (1 - bev_a)).astype(np.uint8)
    out_a = ((bev_a + sat_a * (1 - bev_a)) * 255).astype(np.uint8)

    return np.dstack([out_rgb, out_a])


def create_full_track_image_bev(timesync_file_path, resolution, out_path=None, padding_range_meters=200):
    # load timesync file
    timesync_content = read_timesync_file(timesync_file_path)

    # adma file paths
    adma_values = timesync_content['vehicle_state']
    print('Loading ADMA data...')
    adma_content = [load_adma_file_data(os.path.join(data_path, 'vehicle_state', str(adma_tp[0]) + adma_tp[1])) for adma_tp in adma_values]
    print('Loading ADMA data completed.')

    x_range_meters, y_range_meters, x_max, x_min, y_max, y_min = calculate_track_xy_range_from_gps(adma_content)
    img_h, img_w = calculate_image_resolution(resolution, x_range_meters, y_range_meters, padding_range_meters=padding_range_meters)

    # get satellite image with track information
    sat_image = get_satellite_image(adma_content, padding_range_meters, img_h, img_w)
    sat_image[:,:,:3] = sat_image[:,:,:3][:, :, ::-1]

    # create empty image
    bev_img = np.zeros(shape=(img_h, img_w, 4), dtype=np.uint8)

    lidar_values = timesync_content['middle_lidar']

    assert len(adma_values) == len(lidar_values), 'Length of ADMA and LiDAR data do not match.'

    for i, (adma_con, lidar_val) in tqdm(enumerate(zip(adma_content, lidar_values)), desc='Creating full track BEV image', total=len(adma_values)):
        lidar_content = read_extended_point_cloud_format_npz(os.path.join(data_path, 'middle_lidar', str(lidar_val[0]) + lidar_val[1]))
        fill_bev_img_with_lidar_adma_gps(bev_img, adma_con, lidar_content, resolution, x_min, y_max, padding_range_meters)
    
    for adma_con in tqdm(adma_content, desc='Drawing trajectory into global bev', total=len(adma_values)):
        plot_trajectory_to_global_bev(bev_img, adma_con, resolution, x_min, y_max, padding_range_meters)
        reduce_satellite_alpha_at_trajetory(sat_image, adma_con, resolution, x_min, y_max, padding_range_meters)
    
    # merge images
    new_image = overlay_images(sat_image, bev_img)
    
    # # Desired size
    # target_width = 1024
    # target_height = 1024

    # # Resize image
    # new_image = cv2.resize(new_image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

    # Save
    if out_path:
        cv2.imwrite(out_path, new_image)
    
    return bev_img


if __name__ == '__main__':
    data_path = r'$HIGHWAY_RAW_ROOT/rosbags_converted/di_night_2506'
    timesync_file_path = os.path.join(data_path, 'timesync_info.csv')
    out_path = 'full_track_bev.png'

    # resolution (meter pixel)
    resolution = 0.5  # meter value per pixel
    padding_range_meters = 200

    full_track_image_bev = create_full_track_image_bev(timesync_file_path, resolution, out_path, padding_range_meters)

    print('hier')
