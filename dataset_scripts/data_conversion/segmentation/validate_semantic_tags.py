# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
Empirically check whether the semantic-segmentation camera actually
discriminates WorkIng-CARLA's custom work-zone assets, before trusting it as
a mask/class source anywhere.

See carla_to_coco.py's module docstring for why this is in question: the
saved semantic images are colorized through team_code/utils.py's LUT, which
only defines CARLA's stock 29-class palette -- custom static.prop.* meshes
aren't in it, so they may all collapse into one generic "Static"/"Other"
color, indistinguishable from each other and from unrelated scene clutter.

What this does: for a given frame, take every 3D-annotated object with a
known class (via class_mapping.type_id_to_roadwork_category), project its
center into the camera, and sample the semantic image's pixel color there.
Then report, per class, the distribution of sampled colors.

How to read the output:
  - If each category maps to one (or a couple, allowing for AA/edge noise)
    consistent color, and different categories get different colors -> the
    semantic mask IS usable as a class signal, and carla_to_coco.py's
    projection-only approach is leaving accuracy on the table (swap in a
    proper connected-components mask -- it'll hug the true asset silhouette
    instead of the box-shaped polygon approximation).
  - If most/all categories sample the same one or two colors -> confirms the
    LUT-collapse concern; keep using the 3D-projection approach.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from carla_to_coco import CAMERA_IDS, CAMERA_ID_TO_RGB_DIR, CAMERA_ID_TO_SEM_DIR, IMG_H, IMG_W, _project_point
from class_mapping import type_id_to_roadwork_category


def load_frame(anno_path: Path) -> dict:
    with gzip.open(anno_path, "rt", encoding="utf-8") as f:
        return json.load(f)


def camera_matrices(frame_data: dict):
    mats = {}
    for sensor_name, params in frame_data.get("sensors", {}).items():
        if sensor_name not in CAMERA_IDS:
            continue
        # "intrinsic" is already [[f,0,cx],[0,f,cy],[0,0,1]] on disk -- do not transpose.
        K = np.array(params["intrinsic"])
        ego2cam = np.linalg.inv(np.array(params["cam2ego"]))
        mats[sensor_name] = (ego2cam, K)
    return mats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dir", type=Path)
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--cam", default="CAM_FRONT_LEFT", choices=CAMERA_IDS)
    ap.add_argument("--sample-radius", type=int, default=3, help="pixel radius averaged around each object center")
    args = ap.parse_args()

    anno_files = sorted((args.scene_dir / "anno").glob("*.json.gz"))
    anno_path = anno_files[args.frame]
    # anno/camera files are named by the recording's own frame counter, not
    # contiguous from 0 -- parse the on-disk frame number from the filename
    # rather than assuming it equals args.frame (position in the sorted list).
    frame_num = int(anno_path.name.split(".")[0])
    frame_data = load_frame(anno_path)
    world2ego = np.array(frame_data["bounding_boxes"][0]["world2ego"])
    ego2cam, K = camera_matrices(frame_data)[args.cam]
    world2cam = ego2cam @ world2ego

    sem_path = args.scene_dir / "camera" / CAMERA_ID_TO_SEM_DIR[args.cam] / f"{frame_num:05}.jpg"
    sem_img = cv2.imread(str(sem_path))
    if sem_img is None:
        raise FileNotFoundError(sem_path)

    colors_by_category = defaultdict(list)
    for bbox in frame_data["bounding_boxes"]:
        if bbox.get("class") == "ego_vehicle" or "world_cord" not in bbox:
            continue
        category = type_id_to_roadwork_category(bbox.get("type_id", ""))
        if category is None:
            continue
        center = np.array(bbox["world_cord"]).mean(axis=0)
        p, depth = _project_point(center, world2cam, K)
        if p is None or depth <= 0:
            continue
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < IMG_W and 0 <= y < IMG_H):
            continue
        r = args.sample_radius
        patch = sem_img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        if patch.size == 0:
            continue
        # majority color in the patch, as (B, G, R) tuple
        flat = patch.reshape(-1, 3)
        counts = Counter(map(tuple, flat.tolist()))
        colors_by_category[category].append(counts.most_common(1)[0][0])

    print(f"Sampled semantic-image color at {sum(len(v) for v in colors_by_category.values())} object centers "
          f"in {args.scene_dir.name} frame {args.frame} ({args.cam})\n")

    all_colors_seen = set()
    for category, colors in sorted(colors_by_category.items()):
        c = Counter(colors)
        print(f"{category:30s} n={len(colors):3d}  top colors (BGR): {c.most_common(3)}")
        all_colors_seen.update(colors)

    print()
    if len(all_colors_seen) <= 2:
        print("VERDICT: essentially one color across all categories sampled -- "
              "consistent with the LUT-collapse concern. The semantic mask is "
              "very likely NOT usable as a class signal for these assets. "
              "carla_to_coco.py's 3D-projection approach is the correct call.")
    else:
        print("VERDICT: multiple distinct colors observed across categories -- "
              "the semantic mask *may* be class-discriminative after all. "
              "Check the per-category breakdown above: if each category is "
              "dominated by its own color and categories don't share colors, "
              "it's worth swapping in a connected-components mask for tighter "
              "instance silhouettes than the projected-cuboid polygon.")


if __name__ == "__main__":
    main()
