# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
Standalone QA visualization for WorkIng-CARLA -> COCO annotations.

Thin CLI around carla_to_coco.py's visualize_2d_frame()/visualize_3d_frame()
-- reuses the exact same projection/mask-matching/QC logic (no duplicated
code), just drops the conversion-only flags (--out, --out-dir for coco2d,
--downsample-step) that don't apply to a QA image. Use this when you only
want the overlay picture, without pulling in the full converter's CLI.

--mode 2d (default): the actual 2D annotation that would be stored -- the
real instance-mask polygon where one was matched (raw mode), otherwise the
frame-clipped fallback hull -- plus its COCO `bbox` rectangle (white,
dashed). Green = real mask; red + "[QC]" = mask notably bigger than
expected, likely an undersized 3D box; dim gray + "[SKIP: occluded]" =
mask notably smaller, would be dropped from the real conversion; class
color + "[mask rejected]" = matched a different, much bigger object because
this one is fully occluded, falls back to the expected hull.

--mode 3d: pure 3D-box wireframe -- the object's own 8 world_cord corners
projected and connected (12 edges), plus a 9th point at the box center and
a heading arrow toward the front face. No masks, no bbox rectangle, no
QC/skip/reject logic -- just the 3D annotation geometry itself.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from carla_to_coco import CAMERA_IDS, visualize_2d_frame, visualize_3d_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dirs", nargs="+", type=Path, help="one or more WorkIng-CARLA scene directories (each containing anno/ and camera/)")
    ap.add_argument("--mode", choices=["2d", "3d"], default="2d",
                     help="2d (default): actual 2D annotation (mask/fallback polygon + bbox rectangle). "
                          "3d: wireframe 3D box (8 corners + center + heading).")
    ap.add_argument("--categories", choices=["raw", "roadwork"], default="raw",
                     help="raw (default): draws every object, labeled by its own type_id, with real instance masks when available (2d mode). "
                          "roadwork: only work-zone furniture/signs, labeled by ROADWork category, vertex-hull only (2d mode).")
    ap.add_argument("--no-instance-mask", action="store_true", help="2d mode only: disable instance-mask polygons, vertex-projection only (raw mode)")
    ap.add_argument("--frame", type=int, default=1, help="frame index -- position in the sorted anno/ listing, not the on-disk frame number")
    ap.add_argument("--cam", default="CAM_FRONT_LEFT", choices=CAMERA_IDS)
    ap.add_argument("--out-dir", type=Path, default=Path("qa_overlays"), help="where to write the overlay image(s)")
    args = ap.parse_args()

    for scene_dir in args.scene_dirs:
        suffix = "" if args.mode == "2d" else "_3d"
        out_path = args.out_dir / f"{scene_dir.name}_{args.cam}_{args.frame:05}{suffix}.jpg"
        if args.mode == "2d":
            visualize_2d_frame(
                scene_dir, args.frame, args.cam, out_path,
                category_mode=args.categories, use_instance_mask=not args.no_instance_mask,
            )
        else:
            visualize_3d_frame(
                scene_dir, args.frame, args.cam, out_path,
                category_mode=args.categories,
            )


if __name__ == "__main__":
    main()
