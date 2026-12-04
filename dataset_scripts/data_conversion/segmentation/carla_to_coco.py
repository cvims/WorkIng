# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
Convert WorkIng-CARLA recordings to COCO-format 2D instance annotations.

Two category modes, sharing the same projection/camera-matrix code:

  --categories roadwork (`convert_scenes`, one merged file):
    Work-zone furniture/signs only, remapped through class_mapping.py to
    ROADWork's 17-category taxonomy, for the sim2real evaluation on
    real ROADWork images (Mask R-CNN / Mask DINO). Mask geometry is the
    projected-3D-box convex hull only.

  --categories raw (default, `convert_scenes_per_camera`, one file per
  camera): every object with 3D geometry (vehicles, pedestrians, work-zone
  props, signs -- anything with `world_cord`, still excluding
  `ego_vehicle`), keyed by its own CARLA `type_id` string, no remapping.
  Mask geometry prefers a real per-pixel instance mask (see below), falling
  back to the projected-3D-box hull when a mask isn't available for that
  object.

INSTANCE-MASK POLYGON SOURCE (raw mode only)
---------------------------------------------
`datagen_agent.py` records `sensor.camera.instance_segmentation` and saves
the raw sensor buffer losslessly as PNG: R = semantic tag, G+B = a unique
per-actor id (`actor_id = (G<<8)|B`). That id is a render-internal
numbering and does NOT equal `bounding_boxes[]["id"]` (`str(npc.id)`), so
masks are matched to objects spatially: rasterize the object's own
vertex-projected hull and take a majority vote over the mask pixels inside
it (`_majority_actor_id_in_polygon`). For a fully-occluded object the vote
lands on whatever large object is in front of it, which is what
`mask_reject_ratio` below catches.

QUALITY CHECK / OCCLUSION SKIP / REJECT: three-way comparison between the
matched mask's bbox area and the vertex-projected hull's area, ratio =
mask_area / vertex_area:
  - ratio < (1 - mask_occlusion_skip_ratio) (mask covers under ~20% of the
    expected footprint): something else renders in front of most of this
    object (e.g. a cone lost behind the ones ahead of it in a row) --
    dropped entirely rather than kept as a barely-visible sliver.
  - ratio in the normal range: mask used as the stored polygon -- strictly
    more accurate than a box-shaped silhouette for non-box objects (a
    cone's mask is a cone outline, not a rotated quadrilateral).
  - ratio > (1 + mask_qc_tolerance) but <= mask_reject_ratio: logged as a
    likely-undersized 3D annotation box (real geometry extends past what
    the 3D box implies); mask still used as the stored polygon.
  - ratio > mask_reject_ratio: not a sizing issue, a matching failure --
    the object contributed ~zero pixels of its own, so majority vote
    landed on a different (much bigger) object entirely. Rejected, falls
    back to the vertex-projected hull.
`--visualize` draws all four outcomes distinctly (green/gray/red-QC/orange)
so the thresholds can be sanity-checked against real frames.

3D->2D projection follows the convention of
`team_code/utils.py:get_image_point` (UE4 axis swap, then K).
Depth-based occlusion filtering implements the inverse of
`team_code/utils.py:convert_depth`; degrades to "no occlusion filtering"
on a decode failure rather than crashing.

Run `--visualize` on a handful of frames before a full conversion.
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from class_mapping import ROADWORK_CATEGORIES, ROADWORK_NAME_TO_ID, type_id_to_roadwork_category

try:
    from pycocotools import mask as _pycocotools_mask
except ImportError:
    _pycocotools_mask = None  # fall back to a less-precise cv2 rasterization check, see _polygons_rasterize_nonempty

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Channelization-furniture categories where touching/overlapping same-category
# instances get unioned into one annotation ("wall of barrier is enough").
# Signs, workers, vehicles are NOT in this set -- individual identity matters there.
# roadwork mode only -- doesn't apply to raw mode's broader object scope.
MERGE_CATEGORIES = {"Barrier", "Barricade", "Fence", "Drum", "Cone", "Tubular Marker"}

CAMERA_IDS = ["CAM_LEFT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
CAMERA_ID_TO_RGB_DIR = {
    "CAM_LEFT": "rgb_left", "CAM_FRONT_LEFT": "rgb_front_left", "CAM_FRONT_RIGHT": "rgb_front_right",
    "CAM_RIGHT": "rgb_right", "CAM_BACK_LEFT": "rgb_back_left", "CAM_BACK_RIGHT": "rgb_back_right",
}
CAMERA_ID_TO_DEPTH_DIR = {
    "CAM_LEFT": "depth_left", "CAM_FRONT_LEFT": "depth_front_left", "CAM_FRONT_RIGHT": "depth_front_right",
    "CAM_RIGHT": "depth_right", "CAM_BACK_LEFT": "depth_back_left", "CAM_BACK_RIGHT": "depth_back_right",
}
CAMERA_ID_TO_SEM_DIR = {
    "CAM_LEFT": "semantics_left", "CAM_FRONT_LEFT": "semantics_front_left",
    "CAM_FRONT_RIGHT": "semantics_front_right", "CAM_RIGHT": "semantics_right",
    "CAM_BACK_LEFT": "semantics_back_left", "CAM_BACK_RIGHT": "semantics_back_right",
}
IMG_W, IMG_H = 1920, 1080

# type_ids excluded from raw-mode output even though they have world_cord --
# not meaningful detection targets on their own.
#   static.prop.pole.roadsigns01: the bare support pole spawned alongside a
#   sign graphic (speedlimit/merge/bend/etc, a separate actor) -- just a
#   post, not an object worth its own annotation.
RAW_MODE_EXCLUDED_TYPE_IDS = {"static.prop.pole.roadsigns01"}


# ─── Geometry ──────────────────────────────────────────────────────────────

def _project_point(world_xyz, world2cam, K):
    """Mirrors team_code/utils.py:get_image_point's convention exactly."""
    point = np.array([*world_xyz, 1.0])
    point_camera = world2cam @ point
    # UE4 (x,y,z) -> standard (y, -z, x)
    point_camera = np.array([point_camera[1], -point_camera[2], point_camera[0]])
    depth = point_camera[2]
    if depth <= 1e-3:
        return None, depth  # behind the camera
    point_img = K @ point_camera
    point_img[:2] /= point_img[2]
    return point_img[:2], depth


def _decode_depth_png(depth_png_path: Path) -> Optional[np.ndarray]:
    """
    Best-effort inverse of team_code/utils.py:convert_depth. Returns None
    (rather than raising) on anything unexpected, so callers can fall back to
    "no occlusion filtering" instead of crashing.
    """
    try:
        raw = cv2.imread(str(depth_png_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        if raw.dtype == np.uint8 and raw.ndim == 3:
            # Raw 3-channel BGR depth encoding, as consumed by convert_depth.
            data = raw.astype(np.float32)
            normalized = data @ np.array([65536.0, 256.0, 1.0])
            normalized /= (256 ** 3 - 1)
            return normalized * 1000.0
        if raw.ndim == 2:
            # Already single-channel on disk -- assume it's metres directly.
            return raw.astype(np.float32)
        return None
    except Exception as e:  # noqa: BLE001
        log.warning("depth decode failed for %s: %s", depth_png_path, e)
        return None


def _decode_instance_seg_png(sem_png_path: Path) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """
    Decode a losslessly-saved instance-segmentation PNG (the raw CARLA sensor
    buffer, written by datagen_agent.py's `_png` save path -- see module
    docstring for the encoding). Returns (semantic_tag_map, actor_id_map),
    both (H, W) arrays, or None on any read/format failure so callers can
    fall back to the vertex-projected hull instead of crashing.
    """
    try:
        raw = cv2.imread(str(sem_png_path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] < 3:
            return None
        b, g, r = raw[..., 0], raw[..., 1], raw[..., 2]
        semantic_tag = r
        actor_id = (g.astype(np.uint32) << 8) | b.astype(np.uint32)
        return semantic_tag, actor_id
    except Exception as e:  # noqa: BLE001
        log.warning("instance-seg decode failed for %s: %s", sem_png_path, e)
        return None


def _instance_mask_polygons(
    actor_id_map: np.ndarray, actor_id: int, min_points: int = 3, simplify_epsilon: float = 1.5,
) -> Optional[list[np.ndarray]]:
    """
    All contours belonging to one actor's pixel mask, kept as separate
    polygon parts (COCO multi-polygon segmentation) rather than merged --
    an object split into disconnected regions by occlusion shouldn't
    silently collapse to just its largest visible chunk.

    Raw cv2.findContours output has one point per boundary pixel, which is
    far finer than the mask's real geometric precision (pixel-level
    staircasing, not meaningful shape detail) and bloats the stored JSON.
    approxPolyDP (Douglas-Peucker, epsilon=1.5px) collapses near-collinear
    runs while keeping the true silhouette, matching how manual polygon
    annotations look (~5-10x fewer points, no visible shape change at
    normal zoom).
    """
    mask = (actor_id_map == actor_id).astype(np.uint8)
    if not mask.any():
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        simplified = cv2.approxPolyDP(c, simplify_epsilon, True)
        pts = simplified.reshape(-1, 2).astype(np.float32)
        if len(pts) < min_points:
            pts = c.reshape(-1, 2).astype(np.float32)
        if len(pts) >= min_points:
            polygons.append(pts)
    return polygons or None


def _majority_actor_id_in_polygon(
    actor_id_map: np.ndarray, polygon: np.ndarray,
    depth_map: Optional[np.ndarray] = None, near_depth: Optional[float] = None, occlusion_tol: float = 1.0,
) -> Optional[int]:
    """
    Which mask actor-id an object actually corresponds to, found by
    rasterizing its projected hull and taking a majority vote over the
    (non-background) mask pixels inside it. The instance-segmentation
    buffer's G/B-encoded id is a render-internal numbering that does not
    equal CARLA's `actor.id`, so bbox["id"] cannot be looked up directly.
    Returns None if the polygon covers no (surviving) mask pixels at all.

    depth_map/near_depth, if given: pixels whose recorded scene depth is more
    than occlusion_tol nearer than near_depth (the object's own nearest
    point) are excluded from the vote before counting. The sampling window
    is the *full* projected hull (see _full_projected_hull), so it also
    covers closer occluders; a big close occluder (e.g. a median barrier
    wall) could otherwise out-vote the object's own correctly-tagged pixels.
    Remaining farther background pixels (scenery visible past the object's
    non-rectangular edges) dilute the vote but don't usually win it.
    """
    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1 = min(actor_id_map.shape[1], int(np.ceil(x1)))
    y1 = min(actor_id_map.shape[0], int(np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(canvas, [(polygon - [x0, y0]).astype(np.int32)], 1)
    region_ids = actor_id_map[y0:y1, x0:x1]
    keep = (canvas == 1) & (region_ids != 0)
    if depth_map is not None and near_depth is not None:
        keep &= depth_map[y0:y1, x0:x1] >= (near_depth - occlusion_tol)
    votes = region_ids[keep]
    if votes.size == 0:
        return None
    vals, counts = np.unique(votes, return_counts=True)
    return int(vals[np.argmax(counts)])


def _full_projected_hull(world_cord, world2cam, K) -> Optional[tuple[np.ndarray, float]]:
    """
    Convex hull of ALL 8 box corners' projections, requiring only positive
    depth -- no image-bounds filtering, no depth-occlusion corner-dropping --
    plus the nearest corner's depth (metres; the object's own surface can't
    be any closer than this, used to filter occluder votes out of
    _majority_actor_id_in_polygon). May extend beyond the frame (that's
    fine, callers clip as needed).

    Deliberately NOT the same hull project_object_to_camera returns: that
    one drops any corner outside [0,IMG_W)x[0,IMG_H) or occluded per the
    depth map, which is right for "what to actually draw as this object's
    box" in the depth-aware fallback path, but collapses to a tiny/degenerate
    shape for an object that's heavily occluded yet still partially visible
    (e.g. a car ~95% hidden behind another vehicle keeps only 3-4 corners),
    which makes majority-vote mask matching sample the wrong region, and
    drops objects straddling the frame edge entirely. This wider hull is the
    mask sampling region and the QC/skip/reject ratio baseline instead.
    """
    pts_2d = []
    depths = []
    for corner in world_cord:
        p, d = _project_point(corner, world2cam, K)
        if p is not None and d > 0:
            pts_2d.append(p)
            depths.append(d)
    if len(pts_2d) < 3:
        return None
    hull = cv2.convexHull(np.array(pts_2d, dtype=np.float32))
    return hull.reshape(-1, 2), min(depths)


def _frame_clipped_polygons(hull: np.ndarray) -> Optional[list[np.ndarray]]:
    """
    hull (e.g. from _full_projected_hull) clipped to the visible
    [0,IMG_W)x[0,IMG_H) frame, as real polygon(s) -- via rasterize then
    re-extract contours, not a formal clip algorithm, but exact for this
    purpose and reuses the same pattern as the mask-polygon functions.
    None if the hull doesn't overlap the frame at all.
    """
    x0, y0 = hull.min(axis=0)
    x1, y1 = hull.max(axis=0)
    cx0, cy0 = max(0, int(x0)), max(0, int(y0))
    cx1, cy1 = min(IMG_W, int(np.ceil(x1))), min(IMG_H, int(np.ceil(y1)))
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    canvas = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
    cv2.fillPoly(canvas, [(hull - [cx0, cy0]).astype(np.int32)], 1)
    if not canvas.any():
        return None
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = [c.reshape(-1, 2).astype(np.float32) + [cx0, cy0] for c in contours if len(c) >= 3]
    return polygons or None


def _polygons_bbox_area(polygons: list[np.ndarray]) -> float:
    all_pts = np.vstack(polygons)
    x0, y0 = all_pts.min(axis=0)
    x1, y1 = all_pts.max(axis=0)
    return float(max(0.0, x1 - x0) * max(0.0, y1 - y0))


def _polygons_rasterize_nonempty(polygons: list[np.ndarray]) -> bool:
    """
    True if these polygons cover at least one real pixel once rasterized the
    same way pycocotools does at training time (frPyObjects + decode) --
    that's the actual ground truth, used when pycocotools is importable.
    Vertex-projected hulls for objects seen near edge-on (a bike almost in
    profile, a sign almost end-on) can have a real but sub-pixel
    shoelace-formula area (e.g. area=0.15 on a 31x0.8px bbox) that
    rasterizes to an empty mask. `area` alone doesn't catch this (it's the
    true polygon area, not "does it cover a pixel"); rasterize-and-check does.

    Falls back to cv2.fillPoly when pycocotools isn't installed. That is
    less precise for these degenerate cases (it can rasterize a polygon that
    pycocotools decodes as empty, e.g. bbox height 1.96px), so some slivers
    may slip through without pycocotools. The fully-collapsed (zero-area
    bbox) case is caught either way.

    Fast path: skip the expensive exact check (pycocotools RLE decode,
    ~1.7ms each) for polygons nowhere near degenerate. Empty rasterizations
    only occur below ~2px bbox min-dimension; >=3px leaves headroom.
    """
    all_pts_fast = np.vstack(polygons)
    bbox_w = all_pts_fast[:, 0].max() - all_pts_fast[:, 0].min()
    bbox_h = all_pts_fast[:, 1].max() - all_pts_fast[:, 1].min()
    if min(bbox_w, bbox_h) >= 3:
        return True

    if _pycocotools_mask is not None:
        try:
            segmentation = [p.flatten().tolist() for p in polygons]
            rle = _pycocotools_mask.frPyObjects(segmentation, IMG_H, IMG_W)
            return bool(_pycocotools_mask.decode(rle).any())
        except Exception:  # noqa: BLE001
            pass  # fall through to the cv2 heuristic below

    all_pts = np.vstack(polygons)
    x0, y0 = all_pts.min(axis=0)
    x1, y1 = all_pts.max(axis=0)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(IMG_W, int(np.ceil(x1))), min(IMG_H, int(np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return False
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(canvas, [(p - [x0, y0]).astype(np.int32) for p in polygons], 1)
    return bool(canvas.any())


def project_object_to_camera(world_cord, world2cam, K, depth_map=None, occlusion_tol=1.0):
    """
    Project an object's 8 world-frame corners into a camera, return the convex
    hull of the *visible* projected points as a polygon, or None if the object
    isn't visible at all.

    depth_map, if provided, is used to drop corners whose recorded scene depth
    at that pixel is meaningfully less than the corner's own projected depth
    (i.e. something closer is actually in front of it there).
    """
    pts_2d, depths = [], []
    for corner in world_cord:
        p, d = _project_point(corner, world2cam, K)
        if p is None:
            continue
        x, y = p
        if not (0 <= x < IMG_W and 0 <= y < IMG_H):
            continue
        if depth_map is not None:
            iy, ix = int(np.clip(y, 0, IMG_H - 1)), int(np.clip(x, 0, IMG_W - 1))
            scene_depth = depth_map[iy, ix]
            if scene_depth + occlusion_tol < d:
                continue  # something closer occludes this corner
        pts_2d.append([x, y])
        depths.append(d)

    if len(pts_2d) < 3:
        return None  # not enough visible geometry for a polygon

    pts_2d = np.array(pts_2d, dtype=np.float32)
    hull = cv2.convexHull(pts_2d)
    return hull.reshape(-1, 2)


def polygons_to_coco_ann(polygons: list[np.ndarray], category_id, image_id, ann_id):
    """polygons: one or more parts of a single instance's segmentation
    (multiple parts for objects split by occlusion). bbox/area cover their
    union."""
    all_pts = np.vstack(polygons)
    x0, y0 = all_pts.min(axis=0)
    x1, y1 = all_pts.max(axis=0)
    area = float(sum(cv2.contourArea(p.astype(np.float32)) for p in polygons))
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "segmentation": [p.flatten().tolist() for p in polygons],
        "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
        "area": area,
        "iscrowd": 0,
    }


def _polygons_touch(poly_a, poly_b, tol_px=3.0):
    """Cheap touch/overlap test: True if the axis-aligned boxes (dilated by
    tol_px) intersect. Good enough for deciding whether two barrier segments
    are part of the same "wall" -- not a precise polygon-distance check."""
    ax0, ay0 = poly_a.min(axis=0) - tol_px
    ax1, ay1 = poly_a.max(axis=0) + tol_px
    bx0, by0 = poly_b.min(axis=0) - tol_px
    bx1, by1 = poly_b.max(axis=0) + tol_px
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


def _merge_touching_instances(instances):
    """
    instances: list of (polygon, category_name). For categories in
    MERGE_CATEGORIES, union any that touch/overlap into a single polygon
    (via convex hull of their combined points) -- the "wall of barrier"
    behaviour. Everything else passes through unchanged, one instance per
    object. roadwork mode only.
    """
    mergeable = [i for i in instances if i[1] in MERGE_CATEGORIES]
    rest = [i for i in instances if i[1] not in MERGE_CATEGORIES]

    merged = []
    used = [False] * len(mergeable)
    for i in range(len(mergeable)):
        if used[i]:
            continue
        group_pts = [mergeable[i][0]]
        group_cat = mergeable[i][1]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(len(mergeable)):
                if used[j] or mergeable[j][1] != group_cat:
                    continue
                if any(_polygons_touch(mergeable[j][0], gp) for gp in group_pts):
                    group_pts.append(mergeable[j][0])
                    used[j] = True
                    changed = True
        combined = np.vstack(group_pts)
        hull = cv2.convexHull(combined.astype(np.float32)).reshape(-1, 2)
        merged.append((hull, group_cat))

    return merged + rest


# ─── Frame / scene processing ──────────────────────────────────────────────

_LABEL_PREFIXES_TO_STRIP = ("static.prop.", "vehicle.", "walker.", "traffic.")


def _short_label(category: str) -> str:
    """On-image label only (raw mode) -- strip the leading actor-family
    prefix, keep everything else. NOT category.rsplit(".", 1)[-1]: that
    takes only the piece after the *last* dot, which for e.g.
    "static.prop.speedlimit.wc.40" gives just "40" -- losing exactly the
    part that distinguishes it from every other speed-limit sign. This
    keeps "speedlimit.wc.40". The stored category name is unaffected either
    way; this only changes what's drawn on the QA image."""
    for prefix in _LABEL_PREFIXES_TO_STRIP:
        if category.startswith(prefix):
            return category[len(prefix):]
    return category


def _anno_frame_number(anno_path: Path) -> int:
    """anno/camera files are named by the recording's own frame counter
    (e.g. 00004.json.gz, 00008.jpg, ...) which is NOT contiguous from 0 --
    routes can skip frames, so this must be parsed from the filename rather
    than assumed to equal the file's position in a sorted directory listing."""
    return int(anno_path.name.split(".")[0])


def _all_object_type_ids(scene_dirs: list[Path]) -> list[str]:
    """Sorted unique type_ids across every eligible bounding_boxes entry
    (world_cord present, not ego_vehicle) in the given scenes -- the raw-mode
    category vocabulary. A separate pass over anno/*.json.gz only (no image
    I/O), so category id N means the same asset in every image/annotation
    produced by the same convert_scenes_per_camera call -- but is NOT stable
    across different calls/scenes, since each only sees its own type_ids."""
    type_ids = set()
    for scene_dir in scene_dirs:
        for anno_path in sorted((scene_dir / "anno").glob("*.json.gz")):
            with gzip.open(anno_path, "rt", encoding="utf-8") as f:
                frame_data = json.load(f)
            for bbox in frame_data.get("bounding_boxes", []):
                type_id = bbox.get("type_id", "")
                if (bbox.get("class") == "ego_vehicle" or "world_cord" not in bbox
                        or type_id in RAW_MODE_EXCLUDED_TYPE_IDS):
                    continue
                type_ids.add(type_id)
    return sorted(type_ids)


@dataclass
class SceneConverter:
    scene_dir: Path
    category_mode: str = "raw"  # "raw" or "roadwork"
    category_to_id: dict = field(default_factory=dict)  # required for "raw" mode
    depth_occlusion: bool = True
    use_instance_mask: bool = True  # raw mode only; ignored in roadwork mode
    mask_qc_tolerance: float = 0.10
    # If the mask's visible area is less than (1 - this) of the vertex-projected
    # bbox area, the object is judged heavily occluded (something else is
    # rendered in front of most of its footprint -- e.g. a cone lost behind
    # the ones ahead of it in a row) and dropped entirely rather than kept as
    # a barely-visible sliver annotation. Only applies when a mask decoded
    # (raw mode); the vertex-only fallback path has no per-pixel visibility
    # signal to judge this from.
    mask_occlusion_skip_ratio: float = 0.8
    # A matched mask blob more than this many times bigger than the
    # vertex-projected hull isn't a "the 3D box is undersized" QC case
    # anymore -- it means the majority vote landed on a different (usually
    # much bigger) object entirely, because the real object contributed
    # ~zero visible pixels of its own (fully occluded). Genuine QC cases run
    # <2x; wrong-object matches run 300-1000x. Reject and fall back to the
    # vertex-projected hull instead of keeping a nonsense mask.
    mask_reject_ratio: float = 3.0
    images_by_cam: dict = field(default_factory=lambda: {c: [] for c in CAMERA_IDS})
    annotations_by_cam: dict = field(default_factory=lambda: {c: [] for c in CAMERA_IDS})
    next_image_id: dict = field(default_factory=lambda: {c: 1 for c in CAMERA_IDS})
    next_ann_id: dict = field(default_factory=lambda: {c: 1 for c in CAMERA_IDS})
    qc_flagged: int = 0
    occlusion_skipped: int = 0

    def _load_frame_anno(self, anno_path: Path) -> dict:
        with gzip.open(anno_path, "rt", encoding="utf-8") as f:
            return json.load(f)

    def _camera_matrices(self, frame_data: dict):
        """world2cam and K per camera, from this frame's own 'sensors' block."""
        mats = {}
        for sensor_name, params in frame_data.get("sensors", {}).items():
            if sensor_name not in CAMERA_IDS:
                continue
            # "intrinsic" is stored as [[f,0,cx],[0,f,cy],[0,0,1]], the exact
            # form get_image_point's `K @ point_camera` expects -- do not
            # transpose it.
            K_raw = np.array(params["intrinsic"])
            cam2ego = np.array(params["cam2ego"])
            ego2cam = np.linalg.inv(cam2ego)
            mats[sensor_name] = (ego2cam, K_raw)
        return mats

    def process_frame(self, anno_path: Path, frame_idx: int):
        frame_data = self._load_frame_anno(anno_path)
        world2ego = np.array(frame_data["bounding_boxes"][0]["world2ego"])
        cam_mats = self._camera_matrices(frame_data)

        for cam_id in CAMERA_IDS:
            if cam_id not in cam_mats:
                continue
            ego2cam, K = cam_mats[cam_id]
            world2cam = ego2cam @ world2ego

            rgb_path = self.scene_dir / "camera" / CAMERA_ID_TO_RGB_DIR[cam_id] / f"{frame_idx:05}.jpg"
            if not rgb_path.exists():
                continue

            # Cheap pre-check (no image I/O): does anything project into this
            # camera's FOV at all? PNG decode (depth+semantics, ~12ms each at
            # 1920x1080) dominates runtime, so skip it when there's nothing
            # to annotate in this camera.
            any_visible = any(
                project_object_to_camera(np.array(bbox["world_cord"]), world2cam, K) is not None
                for bbox in frame_data["bounding_boxes"]
                if bbox.get("class") != "ego_vehicle" and "world_cord" in bbox
            )
            if not any_visible:
                continue

            # The depth map is needed even when an instance mask is available:
            # it trims the vertex hull used as the QC/occlusion-skip ratio
            # baseline and as the fallback when an object's mask match fails.
            depth_map = None
            if self.depth_occlusion:
                depth_path = self.scene_dir / "camera" / CAMERA_ID_TO_DEPTH_DIR[cam_id] / f"{frame_idx:05}.png"
                if depth_path.exists():
                    depth_map = _decode_depth_png(depth_path)
                    if depth_map is None:
                        log.warning("depth decode returned None for %s -- proceeding without occlusion filtering", depth_path)

            actor_id_map = None
            if self.category_mode == "raw" and self.use_instance_mask:
                sem_path = self.scene_dir / "camera" / CAMERA_ID_TO_SEM_DIR[cam_id] / f"{frame_idx:05}.png"
                if sem_path.exists():
                    decoded = _decode_instance_seg_png(sem_path)
                    if decoded is not None:
                        _, actor_id_map = decoded

            # (polygons: list[np.ndarray], category_name) -- roadwork mode
            # always has len(polygons) == 1 (mask refinement is raw-only).
            instances = []
            for bbox in frame_data["bounding_boxes"]:
                if bbox.get("class") == "ego_vehicle" or "world_cord" not in bbox:
                    continue

                if self.category_mode == "roadwork":
                    category = type_id_to_roadwork_category(bbox.get("type_id", ""))
                    if category is None:
                        continue  # not a work-zone furniture/sign class this mapping covers
                else:
                    category = bbox.get("type_id", "")
                    if category not in self.category_to_id:
                        continue  # RAW_MODE_EXCLUDED_TYPE_IDS, or not in the pre-scanned vocabulary

                polygons = None

                if self.category_mode == "roadwork":
                    # Depth-aware vertex hull only (sim2real pipeline format).
                    vertex_polygon = project_object_to_camera(
                        np.array(bbox["world_cord"]), world2cam, K, depth_map=depth_map,
                    )
                    if vertex_polygon is not None:
                        polygons = [vertex_polygon]
                else:
                    # raw mode: sample/measure against the FULL projected hull
                    # (no depth-corner-dropping, no bounds-dropping), clipped
                    # only to the visible frame -- not project_object_to_camera's
                    # depth-filtered result, which collapses to a tiny/degenerate
                    # shape for a heavily-occluded-but-partially-visible object
                    # and can lose an edge-straddling object's hull entirely
                    # (see _full_projected_hull).
                    world_cord = np.array(bbox["world_cord"])
                    hull_result = _full_projected_hull(world_cord, world2cam, K)
                    wide_hull, near_depth = hull_result if hull_result is not None else (None, None)
                    expected_polygons = _frame_clipped_polygons(wide_hull) if wide_hull is not None else None

                    if actor_id_map is not None and expected_polygons is not None:
                        matched_id = _majority_actor_id_in_polygon(
                            actor_id_map, wide_hull, depth_map=depth_map, near_depth=near_depth,
                        )
                        if matched_id is None:
                            # Every pixel in the sampling window is either a
                            # closer occluder (e.g. a sign fully behind a bus)
                            # or empty background: the object is not visible.
                            # Drop it instead of using the frame-clipped
                            # fallback, which would draw a box on top of the
                            # occluder.
                            self.occlusion_skipped += 1
                            continue
                        mask_polygons = _instance_mask_polygons(actor_id_map, matched_id)
                        if mask_polygons is not None:
                            expected_area = _polygons_bbox_area(expected_polygons)
                            mask_area = _polygons_bbox_area(mask_polygons)
                            ratio = mask_area / expected_area if expected_area > 0 else 0
                            if ratio > self.mask_reject_ratio:
                                # Vote landed on a different, much bigger object
                                # (this one is fully occluded): fall through to
                                # the frame-clipped hull below.
                                pass
                            elif ratio < (1 - self.mask_occlusion_skip_ratio):
                                # Mostly occluded (e.g. a cone behind others in a
                                # row): drop rather than keep a sliver annotation.
                                self.occlusion_skipped += 1
                                continue
                            else:
                                if ratio > (1 + self.mask_qc_tolerance):
                                    self.qc_flagged += 1
                                    log.info(
                                        "QC: mask bbox area %.0fpx^2 > expected (frame-clipped) bbox %.0fpx^2 (+%.0f%%) "
                                        "-- likely undersized 3D box. id=%s type_id=%s frame=%s cam=%s",
                                        mask_area, expected_area, 100 * (ratio - 1),
                                        bbox.get("id"), bbox.get("type_id"), frame_idx, cam_id,
                                    )
                                polygons = mask_polygons

                    if polygons is None and expected_polygons is not None:
                        polygons = expected_polygons

                if polygons is not None and _polygons_rasterize_nonempty(polygons):
                    instances.append((polygons, category))

            if not instances:
                continue

            if self.category_mode == "roadwork":
                single_poly_instances = [(polys[0], cat) for polys, cat in instances]
                merged = _merge_touching_instances(single_poly_instances)
                instances = [([poly], cat) for poly, cat in merged]

            image_id = self.next_image_id[cam_id]
            self.next_image_id[cam_id] += 1
            self.images_by_cam[cam_id].append({
                "id": image_id,
                "width": IMG_W,
                "height": IMG_H,
                "file_name": str(rgb_path.relative_to(self.scene_dir.parent)),
            })
            for polygons, category in instances:
                category_id = (
                    ROADWORK_NAME_TO_ID[category] if self.category_mode == "roadwork"
                    else self.category_to_id[category]
                )
                ann_id = self.next_ann_id[cam_id]
                self.next_ann_id[cam_id] += 1
                self.annotations_by_cam[cam_id].append(
                    polygons_to_coco_ann(polygons, category_id, image_id, ann_id)
                )

    def run(self, downsample_step: int = 1):
        anno_dir = self.scene_dir / "anno"
        anno_files = sorted(anno_dir.glob("*.json.gz"))
        for i in range(1, len(anno_files), downsample_step):  # skip frame 0: empty at route start, matches carla_utils.py
            frame_idx = _anno_frame_number(anno_files[i])
            try:
                self.process_frame(anno_files[i], frame_idx)
            except Exception as e:  # noqa: BLE001
                log.error("failed on frame %s of %s: %s", anno_files[i], self.scene_dir, e, exc_info=True)


def _run_one_scene(scene_dir: Path, category_mode: str, category_to_id: dict, downsample_step: int, use_instance_mask: bool):
    """The parallelizable unit: one scene's conversion, fully self-contained
    (own anno/camera files, no shared state with any other scene). Must stay
    a plain module-level function, not a closure/method, so
    ProcessPoolExecutor can pickle it to worker processes. Returns plain
    picklable data (dicts/ints), not the SceneConverter itself."""
    conv = SceneConverter(
        scene_dir, category_mode=category_mode, category_to_id=category_to_id,
        use_instance_mask=use_instance_mask,
    )
    conv.run(downsample_step=downsample_step)
    return scene_dir.name, conv.images_by_cam, conv.annotations_by_cam, conv.qc_flagged, conv.occlusion_skipped


def _run_scenes(scene_dirs, category_mode, category_to_id, downsample_step, use_instance_mask, max_workers):
    """Runs _run_one_scene over every scene, sequentially (max_workers None
    or 1) or in parallel (ProcessPoolExecutor). Result order always matches
    scene_dirs order either way (map preserves submission order, not
    completion order) -- so downstream image/annotation-id offsetting is
    identical regardless of worker count, not just the totals.

    Known tradeoff in parallel mode: per-object QC log lines (the "likely
    undersized 3D box" detail, logged from inside process_frame) only
    surface in sequential mode -- Python's logging doesn't propagate across
    process boundaries without extra plumbing. The aggregate qc_flagged/
    occlusion_skipped counts are unaffected either way (real return values,
    not just log output), so nothing is silently lost, just the per-object
    detail lines."""
    if max_workers and max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(
                _run_one_scene, scene_dirs,
                [category_mode] * len(scene_dirs), [category_to_id] * len(scene_dirs),
                [downsample_step] * len(scene_dirs), [use_instance_mask] * len(scene_dirs),
            ))
    return [
        _run_one_scene(scene_dir, category_mode, category_to_id, downsample_step, use_instance_mask)
        for scene_dir in scene_dirs
    ]


def convert_scenes(scene_dirs: list[Path], out_path: Path, downsample_step: int = 1, max_workers: Optional[int] = None):
    """Single merged-file output, ROADWork taxonomy only -- what
    the sim2real (Mask R-CNN / Mask DINO on ROADWork) pipeline consumes. For raw-category,
    per-camera output, use convert_scenes_per_camera instead.

    max_workers: None/1 (default) processes scenes sequentially; >1 uses
    ProcessPoolExecutor -- see _run_scenes for the parallelism/log tradeoff."""
    images, annotations = [], []
    next_image_id, next_ann_id = 1, 1

    results = _run_scenes(scene_dirs, "roadwork", {}, downsample_step, True, max_workers)
    for scene_name, scene_images_by_cam, scene_annotations_by_cam, _qc, _occ in results:
        n_images = n_anns = 0
        for cam_id in CAMERA_IDS:
            id_offset_img = next_image_id - 1
            id_offset_ann = next_ann_id - 1
            for img in scene_images_by_cam[cam_id]:
                img = dict(img)
                img["id"] += id_offset_img
                images.append(img)
            for ann in scene_annotations_by_cam[cam_id]:
                ann = dict(ann)
                ann["id"] += id_offset_ann
                ann["image_id"] += id_offset_img
                annotations.append(ann)
            n_images += len(scene_images_by_cam[cam_id])
            n_anns += len(scene_annotations_by_cam[cam_id])
            next_image_id += len(scene_images_by_cam[cam_id])
            next_ann_id += len(scene_annotations_by_cam[cam_id])
        log.info("%s: %d images, %d instances", scene_name, n_images, n_anns)

    coco = {"images": images, "annotations": annotations, "categories": ROADWORK_CATEGORIES}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(coco, f)
    log.info("wrote %s: %d images, %d annotations", out_path, len(images), len(annotations))


def convert_scenes_per_camera(
    scene_dirs: list[Path],
    out_dir: Path,
    category_mode: str = "raw",
    downsample_step: int = 1,
    use_instance_mask: bool = True,
    max_workers: Optional[int] = None,
):
    """Write one standalone COCO json per camera (<out_dir>/<CAM_ID>.json),
    each scoped to only the objects actually in that camera's FOV.
    category_mode='raw' (default): each object's own type_id as category, no
    remapping, all objects with world_cord. 'roadwork': same taxonomy/scope
    as convert_scenes, just split per camera instead of merged.

    max_workers: None/1 (default) processes scenes sequentially; >1 uses
    ProcessPoolExecutor -- see _run_scenes for the parallelism/log tradeoff."""
    if category_mode == "raw":
        category_to_id = {t: i + 1 for i, t in enumerate(_all_object_type_ids(scene_dirs))}
        categories = [{"id": i, "name": t} for t, i in category_to_id.items()]
    else:
        category_to_id = {}
        categories = ROADWORK_CATEGORIES

    images_by_cam = {c: [] for c in CAMERA_IDS}
    annotations_by_cam = {c: [] for c in CAMERA_IDS}
    offset_img = {c: 0 for c in CAMERA_IDS}
    offset_ann = {c: 0 for c in CAMERA_IDS}
    total_qc_flagged = 0
    total_occlusion_skipped = 0

    results = _run_scenes(scene_dirs, category_mode, category_to_id, downsample_step, use_instance_mask, max_workers)
    for scene_name, scene_images_by_cam, scene_annotations_by_cam, qc, occ in results:
        total_qc_flagged += qc
        total_occlusion_skipped += occ
        for cam_id in CAMERA_IDS:
            for img in scene_images_by_cam[cam_id]:
                img = dict(img)
                img["id"] += offset_img[cam_id]
                images_by_cam[cam_id].append(img)
            for ann in scene_annotations_by_cam[cam_id]:
                ann = dict(ann)
                ann["id"] += offset_ann[cam_id]
                ann["image_id"] += offset_img[cam_id]
                annotations_by_cam[cam_id].append(ann)
            offset_img[cam_id] += len(scene_images_by_cam[cam_id])
            offset_ann[cam_id] += len(scene_annotations_by_cam[cam_id])
        log.info("%s: %s", scene_name, {c: len(scene_images_by_cam[c]) for c in CAMERA_IDS})

    out_dir.mkdir(parents=True, exist_ok=True)
    for cam_id in CAMERA_IDS:
        coco = {"images": images_by_cam[cam_id], "annotations": annotations_by_cam[cam_id], "categories": categories}
        with open(out_dir / f"{cam_id}.json", "w") as f:
            json.dump(coco, f)
        log.info("wrote %s: %d images, %d annotations", out_dir / f"{cam_id}.json",
                  len(images_by_cam[cam_id]), len(annotations_by_cam[cam_id]))
    if total_qc_flagged:
        log.warning(
            "%d object(s) flagged: instance-mask bbox bigger than vertex-projected 3D-box bbox "
            "-- likely undersized 3D boxes, see preceding QC log lines for which ones", total_qc_flagged,
        )
    if total_occlusion_skipped:
        log.info(
            "%d object(s) dropped: instance mask covers less than %.0f%% of the expected "
            "(vertex-projected) footprint -- judged too heavily occluded to annotate",
            total_occlusion_skipped, 100 * (1 - SceneConverter.mask_occlusion_skip_ratio),
        )


# ─── Visual QA ──────────────────────────────────────────────────────────────

# Mirrors create_carla_video.py's _VEHICLE_BASE_TO_KEY / _get_bbox_color --
# same anno schema (bbox["class"] / bbox["base_type"]), same
# dataset_scripts/utils/codes.py palette, so this tool's QA overlays stay
# visually consistent with the repo's other CARLA annotation viewers.
_VEHICLE_BASE_TO_KEY = {
    "car": "Car", "van": "Van", "bus": "Bus", "truck": "Truck",
    "motorcycle": "Motorcycle", "bicycle": "Cyclist",
}


def _class_color(bbox: dict, class_color_codes: dict) -> tuple:
    cls = bbox.get("class", "")
    if cls == "vehicle":
        key = _VEHICLE_BASE_TO_KEY.get(bbox.get("base_type", "").lower(), "OtherVehicle")
        return class_color_codes.get(key, class_color_codes["Other"])
    if cls == "walker":
        return class_color_codes["Pedestrian"]
    # work-zone furniture (class == "traffic_sign") and everything else:
    # codes.py has no per-furniture-type colors.
    return class_color_codes["Other"]


def visualize_2d_frame(
    scene_dir: Path, frame_idx: int, cam_id: str, out_path: Path,
    category_mode: str = "raw", use_instance_mask: bool = True,
):
    """Overlay the actual 2D annotation output -- the real instance-mask
    polygon where one was matched (raw mode), otherwise the frame-clipped
    fallback hull -- plus its COCO `bbox` rectangle. This draws only what
    would actually be stored, not the internal "expected size" reference
    hull used for QC/skip/reject ratio math (see visualize_3d_frame for a
    pure 3D-box wireframe view instead). Outline color follows
    dataset_scripts/utils/codes.py's CLASS_COLOR_CODES (vehicle/pedestrian
    class, work-zone furniture -> "Other") for consistency with the repo's
    other CARLA QA tools. A white dashed rectangle is drawn around whichever
    polygon ends up stored -- same computation as polygons_to_coco_ann
    (axis-aligned min/max of the polygon points), so it's always a true
    rectangle even when the segmentation polygon it wraps isn't. QC-flagged
    objects (mask bbox notably bigger than the expected one) are labeled in
    red; objects the real conversion would drop as too heavily occluded
    (mask bbox notably smaller) are drawn in dim gray instead of being
    hidden, so the skip threshold can be sanity-checked."""
    try:
        import sys
        dataset_scripts_dir = Path(__file__).resolve().parents[2]
        if str(dataset_scripts_dir) not in sys.path:
            sys.path.insert(0, str(dataset_scripts_dir))
        from utils.codes import CLASS_COLOR_CODES
    except ImportError as e:
        log.warning("dataset_scripts/utils/codes.py unavailable (%s) -- falling back to a fixed palette", e)
        CLASS_COLOR_CODES = {"Other": (0, 165, 255)}  # orange, BGR

    conv = SceneConverter(scene_dir, category_mode=category_mode)
    anno_dir = scene_dir / "anno"
    anno_files = sorted(anno_dir.glob("*.json.gz"))
    anno_path = anno_files[frame_idx]
    frame_num = _anno_frame_number(anno_path)
    frame_data = conv._load_frame_anno(anno_path)
    world2ego = np.array(frame_data["bounding_boxes"][0]["world2ego"])
    cam_mats = conv._camera_matrices(frame_data)
    ego2cam, K = cam_mats[cam_id]
    world2cam = ego2cam @ world2ego

    rgb_path = scene_dir / "camera" / CAMERA_ID_TO_RGB_DIR[cam_id] / f"{frame_num:05}.jpg"
    img = cv2.imread(str(rgb_path))
    if img is None:
        raise FileNotFoundError(rgb_path)

    actor_id_map = None
    if category_mode == "raw" and use_instance_mask:
        sem_path = scene_dir / "camera" / CAMERA_ID_TO_SEM_DIR[cam_id] / f"{frame_num:05}.png"
        if sem_path.exists():
            decoded = _decode_instance_seg_png(sem_path)
            if decoded is not None:
                _, actor_id_map = decoded
        else:
            log.warning("no instance-seg PNG at %s -- drawing vertex-projected hulls only", sem_path)

    # Used to exclude closer-occluder votes from majority-vote matching --
    # see _majority_actor_id_in_polygon's docstring.
    depth_map = None
    depth_path = scene_dir / "camera" / CAMERA_ID_TO_DEPTH_DIR[cam_id] / f"{frame_num:05}.png"
    if depth_path.exists():
        depth_map = _decode_depth_png(depth_path)

    QC_COLOR = (0, 0, 255)             # red -- overrides class color, a QC flag demands attention regardless of class
    OCCLUDED_COLOR = (140, 140, 140)   # gray -- overrides class color; would be dropped from the real conversion
    BBOX_COLOR = (255, 255, 255)       # white -- the actual stored COCO `bbox` rectangle, dashed to distinguish from the segmentation polygon outline

    def _draw_dashed_rect(polygons, dash_len=6):
        """The real stored `bbox` (axis-aligned rect around `polygons`, same
        computation as polygons_to_coco_ann) -- dashed so it reads as
        "the box" next to the solid segmentation polygon outline, not a
        second competing shape."""
        all_pts = np.vstack(polygons)
        x0, y0 = all_pts.min(axis=0).astype(int)
        x1, y1 = all_pts.max(axis=0).astype(int)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        for (ax, ay), (bx, by) in zip(corners[:-1], corners[1:]):
            length = max(abs(bx - ax), abs(by - ay), 1)
            n_dashes = max(int(length / dash_len), 1)
            for i in range(0, n_dashes, 2):
                t0, t1 = i / n_dashes, min((i + 1) / n_dashes, 1.0)
                p0 = (int(ax + (bx - ax) * t0), int(ay + (by - ay) * t0))
                p1 = (int(ax + (bx - ax) * t1), int(ay + (by - ay) * t1))
                cv2.line(img, p0, p1, BBOX_COLOR, 1)

    n_drawn, n_qc, n_skip, n_hidden = 0, 0, 0, 0
    for bbox in frame_data["bounding_boxes"]:
        if bbox.get("class") == "ego_vehicle" or "world_cord" not in bbox:
            continue
        if category_mode == "roadwork":
            category = type_id_to_roadwork_category(bbox.get("type_id", ""))
            if category is None:
                continue
        else:
            category = bbox.get("type_id", "")
            if category in RAW_MODE_EXCLUDED_TYPE_IDS:
                continue

        class_color = _class_color(bbox, CLASS_COLOR_CODES)
        label = _short_label(category) if category_mode == "raw" else category

        if category_mode == "roadwork":
            vertex_polygon = project_object_to_camera(np.array(bbox["world_cord"]), world2cam, K)
            if vertex_polygon is not None:
                cv2.polylines(img, [vertex_polygon.astype(np.int32)], True, class_color, 1)
                _draw_dashed_rect([vertex_polygon])
                cv2.putText(img, label, tuple(vertex_polygon.astype(np.int32)[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, class_color, 1, cv2.LINE_AA)
                n_drawn += 1
            continue

        # raw mode: same decision logic as SceneConverter.process_frame.
        world_cord = np.array(bbox["world_cord"])
        hull_result = _full_projected_hull(world_cord, world2cam, K)
        wide_hull, near_depth = hull_result if hull_result is not None else (None, None)
        # Always computed (QC/skip/reject ratio baseline), only drawn when it
        # is the stored polygon.
        expected_polygons = _frame_clipped_polygons(wide_hull) if wide_hull is not None else None

        mask_polygons = None
        if actor_id_map is not None and wide_hull is not None:
            matched_id = _majority_actor_id_in_polygon(
                actor_id_map, wide_hull, depth_map=depth_map, near_depth=near_depth,
            )
            if matched_id is None:
                # Not visible (see process_frame): not drawn.
                n_hidden += 1
                continue
            mask_polygons = _instance_mask_polygons(actor_id_map, matched_id)

        ratio = None
        if mask_polygons is not None and expected_polygons is not None:
            expected_area = _polygons_bbox_area(expected_polygons)
            mask_area = _polygons_bbox_area(mask_polygons)
            ratio = mask_area / expected_area if expected_area > 0 else 0

        if ratio is not None and ratio > SceneConverter.mask_reject_ratio:
            # Mask rejected: drawn like the frame-clipped fallback below.
            if expected_polygons is not None:
                cv2.polylines(img, [p.astype(np.int32) for p in expected_polygons], True, class_color, 1)
                _draw_dashed_rect(expected_polygons)
                cv2.putText(img, f"{label} [mask rejected]", tuple(expected_polygons[0].astype(np.int32)[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, class_color, 1, cv2.LINE_AA)
                n_drawn += 1
        elif ratio is not None and ratio < (1 - SceneConverter.mask_occlusion_skip_ratio):
            # Drawn in gray (not hidden) so the occlusion-skip threshold can be checked.
            cv2.polylines(img, [p.astype(np.int32) for p in mask_polygons], True, OCCLUDED_COLOR, 1)
            _draw_dashed_rect(mask_polygons)
            cv2.putText(img, f"{label} [SKIP: occluded]", tuple(mask_polygons[0].astype(np.int32)[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, OCCLUDED_COLOR, 1, cv2.LINE_AA)
            n_skip += 1
        elif mask_polygons is not None:
            is_qc = ratio is not None and ratio > (1 + SceneConverter.mask_qc_tolerance)
            mask_color = QC_COLOR if is_qc else class_color
            cv2.polylines(img, [p.astype(np.int32) for p in mask_polygons], True, mask_color, 2)
            _draw_dashed_rect(mask_polygons)
            cv2.putText(img, f"{label}{' [QC]' if is_qc else ''}", tuple(mask_polygons[0].astype(np.int32)[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, mask_color, 1, cv2.LINE_AA)
            n_qc += int(is_qc)
            n_drawn += 1
        elif expected_polygons is not None:
            cv2.polylines(img, [p.astype(np.int32) for p in expected_polygons], True, class_color, 1)
            _draw_dashed_rect(expected_polygons)
            cv2.putText(img, label, tuple(expected_polygons[0].astype(np.int32)[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, class_color, 1, cv2.LINE_AA)
            n_drawn += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    log.info("drew %d objects (%d QC-flagged, %d occlusion-skipped shown in gray, %d confirmed-hidden not drawn at all) -> %s",
              n_drawn, n_qc, n_skip, n_hidden, out_path)


# bbox["world_cord"]'s 8 corners come from team_code/utils.py:calculate_cube_vertices,
# in this fixed order: 0-3 are the local +x face (CARLA forward = the object's
# front), 4-7 are local -x (rear); within each group of 4, consecutive local
# (y,z) sign pattern is (+,+),(+,-),(-,+),(-,-). Edges below connect corners
# that differ by exactly one sign flip, i.e. the cuboid's 12 edges.
_BOX_EDGES = [
    (0, 1), (1, 3), (3, 2), (2, 0),  # front face (local +x)
    (4, 5), (5, 7), (7, 6), (6, 4),  # rear face (local -x)
    (0, 4), (1, 5), (2, 6), (3, 7),  # connectors
]
_BOX_FRONT_FACE = (0, 1, 2, 3)


def visualize_3d_frame(
    scene_dir: Path, frame_idx: int, cam_id: str, out_path: Path,
    category_mode: str = "raw",
):
    """Pure 3D-annotation QA: wireframe cuboid from the object's own 8
    world_cord corners (projected, not hulled or clipped -- this is about
    checking the 3D box/projection itself, not the 2D mask pipeline; see
    visualize_2d_frame for that), plus a 9th point at the box center and a
    heading arrow from center to the front face (local +x, CARLA's forward
    convention -- see _BOX_EDGES). No masks, no bbox rectangle, no
    QC/skip/reject logic -- none of that applies here."""
    try:
        import sys
        dataset_scripts_dir = Path(__file__).resolve().parents[2]
        if str(dataset_scripts_dir) not in sys.path:
            sys.path.insert(0, str(dataset_scripts_dir))
        from utils.codes import CLASS_COLOR_CODES
    except ImportError as e:
        log.warning("dataset_scripts/utils/codes.py unavailable (%s) -- falling back to a fixed palette", e)
        CLASS_COLOR_CODES = {"Other": (0, 165, 255)}  # orange, BGR

    conv = SceneConverter(scene_dir, category_mode=category_mode)
    anno_dir = scene_dir / "anno"
    anno_files = sorted(anno_dir.glob("*.json.gz"))
    anno_path = anno_files[frame_idx]
    frame_num = _anno_frame_number(anno_path)
    frame_data = conv._load_frame_anno(anno_path)
    world2ego = np.array(frame_data["bounding_boxes"][0]["world2ego"])
    cam_mats = conv._camera_matrices(frame_data)
    ego2cam, K = cam_mats[cam_id]
    world2cam = ego2cam @ world2ego

    rgb_path = scene_dir / "camera" / CAMERA_ID_TO_RGB_DIR[cam_id] / f"{frame_num:05}.jpg"
    img = cv2.imread(str(rgb_path))
    if img is None:
        raise FileNotFoundError(rgb_path)

    CENTER_COLOR = (0, 255, 255)  # yellow -- the 9th vertex + heading arrow

    n_drawn = 0
    for bbox in frame_data["bounding_boxes"]:
        if bbox.get("class") == "ego_vehicle" or "world_cord" not in bbox:
            continue
        if category_mode == "roadwork":
            category = type_id_to_roadwork_category(bbox.get("type_id", ""))
            if category is None:
                continue
        else:
            category = bbox.get("type_id", "")
            if category in RAW_MODE_EXCLUDED_TYPE_IDS:
                continue

        class_color = _class_color(bbox, CLASS_COLOR_CODES)
        label = _short_label(category) if category_mode == "raw" else category

        pts = []
        for corner in bbox["world_cord"]:
            p, d = _project_point(corner, world2cam, K)
            pts.append(p if (p is not None and d > 0) else None)
        if all(p is None for p in pts):
            continue

        for i, j in _BOX_EDGES:
            if pts[i] is not None and pts[j] is not None:
                cv2.line(img, tuple(pts[i].astype(int)), tuple(pts[j].astype(int)), class_color, 1)
        for p in pts:
            if p is not None:
                cv2.circle(img, tuple(p.astype(int)), 3, class_color, -1)

        visible_pts = [p for p in pts if p is not None]
        center_2d = np.mean(visible_pts, axis=0)
        cv2.circle(img, tuple(center_2d.astype(int)), 4, CENTER_COLOR, -1)
        front_pts = [pts[i] for i in _BOX_FRONT_FACE if pts[i] is not None]
        if front_pts:
            front_center = np.mean(front_pts, axis=0)
            cv2.arrowedLine(img, tuple(center_2d.astype(int)), tuple(front_center.astype(int)),
                             CENTER_COLOR, 2, tipLength=0.3)

        cv2.putText(img, label, tuple(center_2d.astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, class_color, 1, cv2.LINE_AA)
        n_drawn += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    log.info("drew %d 3D boxes -> %s", n_drawn, out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dirs", nargs="+", type=Path, help="one or more WorkIng-CARLA scene directories (each containing anno/ and camera/)")
    ap.add_argument("--categories", choices=["raw", "roadwork"], default="raw",
                     help="raw (default): each object's own type_id as category, all objects, one file per camera. "
                          "roadwork: ROADWork-taxonomy work-zone furniture only, one merged file -- for the sim2real pipeline.")
    ap.add_argument("--out", type=Path, default=None, help="merged-file output path (roadwork mode)")
    ap.add_argument("--out-dir", type=Path, default=None, help="per-camera output dir (raw mode; default <scene_dir>/coco2d for a single scene)")
    ap.add_argument("--downsample-step", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1,
                     help="process this many scenes in parallel (ProcessPoolExecutor) -- each scene is fully "
                          "independent, so this is a straightforward win for multi-scene batches. Default 1 "
                          "(sequential). Per-object QC log lines only appear with --workers 1 (Python logging "
                          "doesn't cross process boundaries); the aggregate QC/occlusion-skip counts are accurate either way.")
    ap.add_argument("--no-instance-mask", action="store_true", help="disable instance-mask polygons, vertex-projection only (raw mode)")
    ap.add_argument("--visualize", choices=["2d", "3d"], default=None,
                     help="write one QA overlay image per scene instead of converting -- "
                          "'2d': the actual 2D annotation (mask/fallback polygon + bbox rectangle); "
                          "'3d': wireframe 3D box (8 corners + center + heading), no mask pipeline involved")
    ap.add_argument("--frame", type=int, default=1, help="frame index for --visualize")
    ap.add_argument("--cam", default="CAM_FRONT_LEFT", choices=CAMERA_IDS)
    args = ap.parse_args()

    if args.visualize == "2d":
        for scene_dir in args.scene_dirs:
            visualize_2d_frame(
                scene_dir, args.frame, args.cam,
                Path("qa_overlays") / f"{scene_dir.name}_{args.cam}_{args.frame:05}.jpg",
                category_mode=args.categories, use_instance_mask=not args.no_instance_mask,
            )
        return
    if args.visualize == "3d":
        for scene_dir in args.scene_dirs:
            visualize_3d_frame(
                scene_dir, args.frame, args.cam,
                Path("qa_overlays") / f"{scene_dir.name}_{args.cam}_{args.frame:05}_3d.jpg",
                category_mode=args.categories,
            )
        return

    if args.categories == "roadwork":
        convert_scenes(
            args.scene_dirs, args.out or Path("instances_workingcarla.json"),
            downsample_step=args.downsample_step, max_workers=args.workers,
        )
    else:
        if args.out is not None:
            ap.error("--out is only valid with --categories roadwork; use --out-dir for raw mode")
        out_dir = args.out_dir or (args.scene_dirs[0] / "coco2d" if len(args.scene_dirs) == 1 else None)
        if out_dir is None:
            ap.error("--out-dir is required when converting multiple scenes in raw mode")
        convert_scenes_per_camera(
            args.scene_dirs, out_dir, downsample_step=args.downsample_step,
            use_instance_mask=not args.no_instance_mask, max_workers=args.workers,
        )


if __name__ == "__main__":
    main()
