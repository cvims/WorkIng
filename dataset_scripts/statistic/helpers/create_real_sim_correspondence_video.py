# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import cv2
import numpy as np


def read_mp4_frames(path, start_frame=None, end_frame=None):
    """
    Read frames from an mp4 video file.

    Args:
        path (str): Path to mp4 file
        start_frame (int, optional): First frame index to read (inclusive)
        end_frame (int, optional): Last frame index to read (inclusive)

    Returns:
        list: List of frames (numpy arrays in BGR format)
    """

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Default frame range
    if start_frame is None:
        start_frame = 0
    if end_frame is None or end_frame >= total_frames:
        end_frame = total_frames - 1

    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("Invalid frame range")

    frames = []

    # Jump to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame

    while current_frame <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        frames.append(frame)
        current_frame += 1

    cap.release()

    return frames


def write_mp4(frames, output_path, fps=10):
    """
    Write frames to an MP4 file.

    Args:
        frames (list[np.ndarray]): List of BGR frames
        output_path (str): Output mp4 file path
        fps (int): Frames per second
    """

    if len(frames) == 0:
        raise ValueError("No frames to write")

    # --- Create output directory ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # --- Get frame size ---
    h, w = frames[0].shape[:2]

    # --- Create VideoWriter ---
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # good default
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    if not writer.isOpened():
        raise ValueError(f"Could not open video writer for {output_path}")

    # --- Write frames ---
    for frame in frames:
        writer.write(frame)

    writer.release()


def read_carla_frames(_dir, start_frame=None, end_frame=None):
    _list = os.listdir(_dir)
    _list = sorted([os.path.join(_dir, elem) for elem in _list])
    _list = _list[start_frame:end_frame]

    images = [cv2.imread(_img_path) for _img_path in _list]

    return images


def combine_frames(left, right, final_size=(1920, 1080)):
    h_l, w_l = left.shape[:2]
    h_r, w_r = right.shape[:2]

    assert h_l == h_r and w_l == w_r, 'Make sure the frames match in dimension.'

    new_img = np.ndarray(shape=(h_l, w_l+w_r, 3), dtype=np.uint8)
    new_img[:h_l, :w_l,:] = left
    new_img[:h_l, w_l:w_l+w_r,:] = right

    new_img = cv2.resize(new_img, dsize=final_size)

    return new_img


def combine_big_frame(images, lidar):
    assert len(images) == 6, "Expected 6 camera images"

    W, H = 1920, 1080
    row_h = H // 4          # 270
    cam_w = W // 3          # 640

    # --- Resize camera images ---
    cams = [
        cv2.resize(img, (cam_w, row_h))
        for img in images
    ]

    # --- Resize lidar image ---
    lidar_resized = cv2.resize(lidar, (W, row_h * 2))

    # --- Allocate final frame ---
    new_img = np.zeros((H, W, 3), dtype=np.uint8)

    # --- Top camera row ---
    for i in range(3):
        new_img[0:row_h, i * cam_w:(i + 1) * cam_w] = cams[i]

    # --- Lidar (middle two rows) ---
    new_img[row_h:row_h * 3, 0:W] = lidar_resized

    # --- Bottom camera row ---
    for i in range(3):
        new_img[row_h * 3:H, i * cam_w:(i + 1) * cam_w] = cams[i + 3]

    return new_img


if __name__ == '__main__':
    # side-by-side image / video
    carla_frames_dir = r'videos_frames_carla/day/suburban/1/front_left_camera'
    mp4_file_path = r'videos/day/suburban/1/front_left_camera/camera_plain/front_left_camera.mp4'

    new_file_video_path = r'videos_generated/day/suburban/1/combined.mp4'

    ## highway settings
    # start_frame_mp4 = 90
    # end_frame_mp4 = 140

    # start_frame_carla = 90
    # end_frame_carla = 140

    ## suburban settings
    start_frame_mp4 = 10
    end_frame_mp4 = 60

    start_frame_carla = 12
    end_frame_carla = 62

    carla_frames = read_carla_frames(carla_frames_dir, start_frame=start_frame_carla, end_frame=end_frame_carla)
    mp4_frames = read_mp4_frames(mp4_file_path, start_frame=start_frame_mp4, end_frame=end_frame_mp4)

    new_frames = []
    for frame1, frame2 in zip(mp4_frames, carla_frames):
        new_frame = combine_frames(frame1, frame2, (1920, 1080))
        # cv2.imwrite('test.jpg', new_frame)
        new_frames.append(new_frame)

    write_mp4(new_frames, new_file_video_path, fps=10)


    # big image (day urban)


    # new_file_video_path = r'videos_generated/day/urban/1/bigframe.mp4'

    # start_frame_mp4 = 0
    # end_frame_mp4 = 100

    # start_frame_carla = 0
    # end_frame_carla = 100

    # front_left_camera = r'videos/day/urban/1/front_left_camera/camera_plain/front_left_camera.mp4'
    # left_camera = r'videos/day/urban/1/left_camera/camera_plain/left_camera.mp4'
    # back_left_camera = r'videos/day/urban/1/back_left_camera/camera_plain/back_left_camera.mp4'
    # middle_lidar = r'videos/day/urban/1/middle_lidar/lidar_plain/lidar_bev.mp4'
    # front_right_dir = r'videos_frames_carla/day/urban/1/front_right_camera'
    # right_dir = r'videos_frames_carla/day/urban/1/right_camera'
    # back_right_dir = r'videos_frames_carla/day/urban/1/back_right_camera'

    # mp4_frames_front_left = read_mp4_frames(front_left_camera, start_frame=start_frame_mp4, end_frame=end_frame_mp4)
    # mp4_frames_left = read_mp4_frames(left_camera, start_frame=start_frame_mp4, end_frame=end_frame_mp4)
    # mp4_frames_back_left = read_mp4_frames(back_left_camera, start_frame=start_frame_mp4, end_frame=end_frame_mp4)

    # lidar_frame = read_mp4_frames(middle_lidar, start_frame=start_frame_mp4, end_frame=end_frame_mp4)

    # carla_frames_front_right = read_carla_frames(front_right_dir, start_frame=start_frame_carla, end_frame=end_frame_carla)
    # carla_frames_right = read_carla_frames(right_dir, start_frame=start_frame_carla, end_frame=end_frame_carla)
    # carla_frames_back_right = read_carla_frames(back_right_dir, start_frame=start_frame_carla, end_frame=end_frame_carla)

    # new_frames = []
    # for lidar, *img in zip(lidar_frame,
    #                        carla_frames_front_right, carla_frames_right, carla_frames_back_right,
    #                        mp4_frames_front_left, mp4_frames_left, mp4_frames_back_left):   
    #     new_frames.append(combine_big_frame(img, lidar))


    # write_mp4(new_frames, new_file_video_path, fps=10)
