# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
visualize_samples.py

Render BEV + 6-camera panels for good / bad detection samples
selected by sample_selector.py.

Each figure:
  Left  — BEV: LiDAR point cloud + GT boxes (solid) + pred boxes (dashed)
  Right — 3×2 camera grid: RGB images with 3D boxes projected onto them

Coordinate system:
  GT bbox_3d  : LiDAR frame  [cx, cy, cz, dx, dy, dz, yaw]
  Predictions : global = ego frame (ego2global = I for this dataset)
                transformed → LiDAR frame via inv(lidar2ego)

Output per sample:
  {out_dir}/{model}/{split}/{good|bad}_{rank:02d}_{token[:8]}.png

Usage:
  python tools/analysis_tools/visualize_samples.py \\
      --stats        work_dirs/case_analysis/sample_stats.json \\
      --results-root work_dirs/case_analysis \\
      --data-root    data/nuscenes-working \\
      --out-dir      work_dirs/case_analysis/vis \\
      --score-thr 0.3 --range-m 60
"""

import argparse
import json
import math
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from PIL import Image

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODELS = ['CenterPoint', 'PETR', 'BEVFusion']
SPLITS = ['day', 'night']

IDX_TO_CLASS = {
    0: 'car', 1: 'truck', 2: 'trailer', 3: 'bus',
    4: 'bicycle', 5: 'motorcycle', 6: 'pedestrian', 7: 'barrier',
}

CLASS_COLORS = {
    'car':         '#4FC3F7',
    'truck':       '#FFB74D',
    'trailer':     '#CE93D8',
    'bus':         '#EF9A9A',
    'bicycle':     '#80CBC4',
    'motorcycle':  '#A5D6A7',
    'pedestrian':  '#FFF176',
    'barrier':     '#BCAAA4',
}

# Error-type colours for predictions and missed GTs
PRED_ERROR_COLORS = {
    'TP':  '#00E676',   # green   — correct detection
    'Cls': '#E040FB',   # magenta — right place, wrong class
    'Loc': '#FFEA00',   # yellow  — right class, off position
    'Bkg': '#FF6D00',   # orange  — hallucination FP
}
GT_FN_COLOR = '#FF1744'   # red — missed GT (false negative)

# Per-model identity colours (used in comparison figures)
MODEL_COLORS = {
    'CenterPoint': '#00BCD4',   # teal
    'PETR':        '#FF9800',   # amber
    'BEVFusion':   '#E91E63',   # pink
}

# Camera layout: row-major 3×2 grid
CAM_ORDER  = ['front_left_camera', 'front_right_camera',
              'left_camera',        'right_camera',
              'back_left_camera',   'back_right_camera']
CAM_LABELS = ['Front-L', 'Front-R', 'Left', 'Right', 'Back-L', 'Back-R']

# Box edge pairs for a 3-D cuboid (indices into the 8-corner array)
#
# Corner ordering produced by box_3d_corners():
#   0:(+hl,+hw,+hh)  1:(+hl,+hw,-hh)  2:(+hl,-hw,+hh)  3:(+hl,-hw,-hh)
#   4:(-hl,+hw,+hh)  5:(-hl,+hw,-hh)  6:(-hl,-hw,+hh)  7:(-hl,-hw,-hh)
BOX_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 3),   # front face
    (4, 5), (4, 6), (5, 7), (6, 7),   # back  face
    (0, 4), (1, 5), (2, 6), (3, 7),   # lateral edges
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def quat_to_yaw(w, x, y, z) -> float:
    return np.arctan2(2.0 * (w * z + x * y),
                      1.0 - 2.0 * (y * y + z * z))


def rot_matrix_to_yaw(R: np.ndarray) -> float:
    return np.arctan2(R[1, 0], R[0, 0])


def box_3d_corners(cx, cy, cz, dx, dy, dz, yaw) -> np.ndarray:
    """
    Return (8, 3) corner array in the same frame as the input centre.
    dx = length (along heading), dy = width, dz = height.
    """
    hl, hw, hh = dx / 2.0, dy / 2.0, dz / 2.0
    local = np.array([
        [ hl,  hw,  hh], [ hl,  hw, -hh],
        [ hl, -hw,  hh], [ hl, -hw, -hh],
        [-hl,  hw,  hh], [-hl,  hw, -hh],
        [-hl, -hw,  hh], [-hl, -hw, -hh],
    ])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return local @ R.T + np.array([cx, cy, cz])


def bev_box_corners(cx, cy, dx, dy, yaw) -> np.ndarray:
    """5×2 closed BEV polygon."""
    hl, hw = dx / 2.0, dy / 2.0
    local  = np.array([[ hl,  hw], [-hl,  hw], [-hl, -hw], [ hl, -hw]])
    c, s   = np.cos(yaw), np.sin(yaw)
    R      = np.array([[c, -s], [s, c]])
    world  = local @ R.T + np.array([cx, cy])
    return np.vstack([world, world[0]])


def pred_to_lidar(translation, rotation_wxyz, size,
                  ego2lidar: np.ndarray) -> tuple:
    """
    Convert NuScenes-format prediction (ego frame) → LiDAR frame.
    size = [width, length, height]  →  dx=length, dy=width, dz=height
    Returns (cx, cy, cz, dx, dy, dz, yaw).
    """
    tx, ty, tz = translation
    w, x, y, z = rotation_wxyz
    pos_lidar = ego2lidar @ np.array([tx, ty, tz, 1.0])
    yaw_lidar = quat_to_yaw(w, x, y, z) + rot_matrix_to_yaw(ego2lidar[:3, :3])
    width, length, height = size
    return (pos_lidar[0], pos_lidar[1], pos_lidar[2],
            length, width, height, yaw_lidar)


def project_corners(corners_lidar: np.ndarray,
                    lidar2cam: np.ndarray,
                    cam2img: np.ndarray,
                    img_w: int, img_h: int,
                    margin: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    Project (8, 3) LiDAR-frame corners onto an image.

    Returns:
      pts_2d  (8, 2)  pixel coordinates (may be outside image)
      valid   (8,)    bool — True when in front of camera
    """
    n = corners_lidar.shape[0]
    corners_h = np.hstack([corners_lidar, np.ones((n, 1))])
    corners_cam = (np.array(lidar2cam) @ corners_h.T).T[:, :3]   # (8, 3)
    valid = corners_cam[:, 2] > 0.1                               # in front

    # Avoid divide-by-zero for behind-camera points
    depth = np.where(valid, corners_cam[:, 2], 1.0)
    K     = np.array(cam2img)
    pts   = (K @ corners_cam.T).T                                 # (8, 3)
    pts_2d = pts[:, :2] / depth[:, None]                          # (8, 2)

    in_img = (
        (pts_2d[:, 0] >= -margin) & (pts_2d[:, 0] < img_w + margin) &
        (pts_2d[:, 1] >= -margin) & (pts_2d[:, 1] < img_h + margin)
    )
    return pts_2d, valid & in_img


# ---------------------------------------------------------------------------
# Error-type labelling (TIDE-style, for colouring boxes in the visualizer)
# ---------------------------------------------------------------------------

def label_boxes_for_vis(gt_boxes, pred_boxes, match_dist=2.0, loc_dist=4.0):
    """
    Assign TIDE-style labels to each GT and pred box.
    gt_boxes:   [(cx,cy,cz,dx,dy,dz,yaw, name), ...]
    pred_boxes: [(cx,cy,cz,dx,dy,dz,yaw, name, score), ...]
    Returns:
      gt_labels   — list of 'matched' | 'FN'
      pred_labels — list of 'TP' | 'Cls' | 'Loc' | 'Bkg'
    """
    preds_by_score = sorted(range(len(pred_boxes)),
                            key=lambda i: pred_boxes[i][8], reverse=True)
    gt_matched  = [False] * len(gt_boxes)
    pred_labels = ['Bkg'] * len(pred_boxes)

    for pi in preds_by_score:
        pb = pred_boxes[pi]
        pcx, pcy, pname = pb[0], pb[1], pb[7]
        best_d, best_gi, best_same = float('inf'), -1, False
        for gi, gb in enumerate(gt_boxes):
            if gt_matched[gi]:
                continue
            d = math.sqrt((pcx - gb[0]) ** 2 + (pcy - gb[1]) ** 2)
            if d < best_d:
                best_d, best_gi, best_same = d, gi, (pname == gb[7])
        if best_gi >= 0 and best_d <= match_dist:
            gt_matched[best_gi] = True
            pred_labels[pi] = 'TP' if best_same else 'Cls'
        else:
            for gi, gb in enumerate(gt_boxes):
                if gt_matched[gi]:
                    continue
                if pname == gb[7]:
                    d = math.sqrt((pcx - gb[0]) ** 2 + (pcy - gb[1]) ** 2)
                    if match_dist < d <= loc_dist:
                        pred_labels[pi] = 'Loc'
                        break

    gt_labels = ['matched' if m else 'FN' for m in gt_matched]
    return gt_labels, pred_labels


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_bev_box(ax, cx, cy, dx, dy, yaw, color,
                 linestyle='-', linewidth=1.5, range_m=60.0, alpha=0.95):
    if abs(cx) > range_m or abs(cy) > range_m:
        return
    corners = bev_box_corners(cx, cy, dx, dy, yaw)
    ax.plot(corners[:, 0], corners[:, 1], ls=linestyle,
            color=color, lw=linewidth, alpha=alpha)
    c_, s_ = np.cos(yaw), np.sin(yaw)
    ax.annotate('', xy=(cx + c_ * dx * 0.45, cy + s_ * dx * 0.45),
                xytext=(cx, cy),
                arrowprops=dict(arrowstyle='->', color=color, lw=0.8))


def draw_box_on_image(ax, corners_3d_lidar: np.ndarray, color: str,
                      lidar2cam, cam2img, img_w: int, img_h: int,
                      linestyle='-', linewidth=1.0, alpha=0.9):
    """Draw projected 3-D box edges on a camera axes."""
    pts_2d, valid = project_corners(
        corners_3d_lidar, lidar2cam, cam2img, img_w, img_h
    )
    for i, j in BOX_EDGES:
        if valid[i] and valid[j]:
            ax.plot([pts_2d[i, 0], pts_2d[j, 0]],
                    [pts_2d[i, 1], pts_2d[j, 1]],
                    ls=linestyle, color=color,
                    lw=linewidth, alpha=alpha)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_gt_map(data_root: str, split: str) -> dict:
    pkl = os.path.join(data_root, split, 'nuscenes-working_infos_test.pkl')
    with open(pkl, 'rb') as f:
        raw = pickle.load(f)
    return {s['token']: s for s in raw['data_list']}


def load_preds_map(results_root: str, model: str, split: str) -> dict:
    p = os.path.join(results_root, model, split,
                     'results_nusc', 'pred_instances_3d', 'results_nusc.json')
    with open(p) as f:
        return json.load(f)['results']


# ---------------------------------------------------------------------------
# Single-sample figure
# ---------------------------------------------------------------------------

def render_sample(token: str, label: str, rank: int,
                  sample: dict, sample_preds: list,
                  data_root: str, split: str, model: str,
                  score_thr: float, range_m: float, out_path: str,
                  match_dist: float = 2.0, loc_dist: float = 4.0):

    lidar2ego  = np.array(sample['lidar_points']['lidar2ego'])
    ego2lidar  = np.linalg.inv(lidar2ego)

    # ── Collect boxes in LiDAR frame ─────────────────────────────────────────
    gt_boxes   = []   # list of (cx,cy,cz,dx,dy,dz,yaw, class_name)
    for inst in sample['instances']:
        if inst.get('num_lidar_pts', 1) == 0:
            continue
        b    = inst['bbox_3d']           # [cx,cy,cz,dx,dy,dz,yaw] LiDAR frame
        name = IDX_TO_CLASS.get(inst['bbox_label_3d'], 'car')
        gt_boxes.append((*b, name))

    pred_boxes = []   # list of (cx,cy,cz,dx,dy,dz,yaw, class_name, score)
    above_thr  = [p for p in sample_preds if p['detection_score'] >= score_thr]
    for pred in above_thr:
        cx, cy, cz, dx, dy, dz, yaw = pred_to_lidar(
            pred['translation'], pred['rotation'], pred['size'], ego2lidar
        )
        pred_boxes.append((cx, cy, cz, dx, dy, dz, yaw,
                           pred['detection_name'], pred['detection_score']))

    # Assign error-type labels for coloured visualization
    gt_labels, pred_labels = label_boxes_for_vis(
        gt_boxes, pred_boxes, match_dist, loc_dist
    )

    # ── Load LiDAR point cloud ───────────────────────────────────────────────
    lidar_file = os.path.join(
        data_root, split, 'samples', 'middle_lidar',
        sample['lidar_points']['lidar_path']
    )
    try:
        pts = np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 5)
    except Exception:
        pts = np.zeros((0, 5), dtype=np.float32)

    mask = (np.abs(pts[:, 0]) < range_m) & (np.abs(pts[:, 1]) < range_m)
    pts  = pts[mask]
    if len(pts) > 120_000:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), 120_000, replace=False)]

    # ── Figure layout ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 10), facecolor='#111111')
    ax_bev  = fig.add_axes([0.01, 0.02, 0.42, 0.94])
    cam_axes = []
    for row in range(3):
        for col in range(2):
            ax = fig.add_axes([
                0.45 + col * 0.275,
                0.675 - row * 0.335,
                0.265, 0.315,
            ])
            cam_axes.append(ax)

    # ── BEV ──────────────────────────────────────────────────────────────────
    ax_bev.set_facecolor('#111111')

    if len(pts) > 0:
        z_norm = np.clip((pts[:, 2] + 3.0) / 5.0, 0, 1)
        ax_bev.scatter(pts[:, 0], pts[:, 1], c=z_norm, s=0.15,
                       cmap='plasma', alpha=0.5, linewidths=0, rasterized=True)

    # GT boxes: class colour when matched, red when missed (FN)
    seen_gt_classes = set()
    has_fn = False
    for (*b, name), gt_lbl in zip(gt_boxes, gt_labels):
        if gt_lbl == 'FN':
            color, lw = GT_FN_COLOR, 2.5
            has_fn = True
        else:
            color, lw = CLASS_COLORS.get(name, '#ffffff'), 1.8
            seen_gt_classes.add(name)
        draw_bev_box(ax_bev, b[0], b[1], b[3], b[4], b[6],
                     color, '-', lw, range_m)

    # Pred boxes: error-type colour, dashed
    seen_pred_errors = set()
    for (*b, name, score), p_lbl in zip(pred_boxes, pred_labels):
        color = PRED_ERROR_COLORS.get(p_lbl, '#ffffff')
        draw_bev_box(ax_bev, b[0], b[1], b[3], b[4], b[6],
                     color, '--', 1.5, range_m, alpha=0.85)
        ax_bev.text(b[0], b[1], f'{score:.2f}',
                    color=color, fontsize=4.5, ha='center', va='center')
        seen_pred_errors.add(p_lbl)

    for r in [20, 40, 60]:
        if r <= range_m:
            ax_bev.add_patch(plt.Circle(
                (0, 0), r, fill=False,
                color='#444444', linewidth=0.5, linestyle=':'
            ))
            ax_bev.text(0, r + 1, f'{r}m', color='#666666',
                        fontsize=7, ha='center')
    ax_bev.plot(0, 0, 'w*', markersize=12, zorder=10)

    legend_items = []
    # GT matched — one entry per class present
    for name in sorted(seen_gt_classes):
        legend_items.append(mpatches.Patch(
            facecolor='none', edgecolor=CLASS_COLORS.get(name, '#ffffff'),
            linewidth=1.8, label=f'GT: {name}'
        ))
    if has_fn:
        legend_items.append(mpatches.Patch(
            facecolor='none', edgecolor=GT_FN_COLOR, linewidth=2.5,
            label='GT: Missed (FN)'
        ))
    # Pred error types
    _err_labels = {
        'TP':  'Pred: TP',
        'Cls': 'Pred: Cls (class confusion)',
        'Loc': 'Pred: Loc (off position)',
        'Bkg': 'Pred: Bkg (hallucination)',
    }
    for err in ['TP', 'Cls', 'Loc', 'Bkg']:
        if err in seen_pred_errors:
            legend_items.append(Line2D(
                [0], [0], color=PRED_ERROR_COLORS[err], linestyle='--',
                linewidth=1.5, label=_err_labels[err]
            ))
    if legend_items:
        leg = ax_bev.legend(handles=legend_items, loc='upper right',
                             fontsize=6.5, facecolor='#2a2a2a',
                             edgecolor='#555555', framealpha=0.9)
        for txt in leg.get_texts():
            txt.set_color('white')

    ax_bev.set_xlim(-range_m, range_m)
    ax_bev.set_ylim(-range_m, range_m)
    ax_bev.set_aspect('equal')
    ax_bev.tick_params(colors='#888888', labelsize=7)
    ax_bev.set_xlabel('x — forward (m)', color='#888888', fontsize=8)
    ax_bev.set_ylabel('y — left (m)',    color='#888888', fontsize=8)
    for spine in ax_bev.spines.values():
        spine.set_edgecolor('#444444')
    ax_bev.set_title(
        f'{model}  |  {split}  |  #{rank}  [{label}]\n'
        f'GT={len(gt_boxes)}  Pred(≥{score_thr})={len(pred_boxes)}'
        f'   token={token[:16]}…',
        color='white', fontsize=9, pad=4
    )

    # ── Camera panels with projected 3-D boxes ───────────────────────────────
    for ax_cam, cam_key, cam_lbl in zip(cam_axes, CAM_ORDER, CAM_LABELS):
        ax_cam.set_facecolor('#1a1a1a')
        ax_cam.set_xticks([]); ax_cam.set_yticks([])
        for spine in ax_cam.spines.values():
            spine.set_edgecolor('#333333')

        cam_info = sample['images'].get(cam_key)
        if cam_info is None:
            ax_cam.text(0.5, 0.5, cam_lbl, color='#555555',
                        ha='center', va='center',
                        transform=ax_cam.transAxes, fontsize=8)
            continue

        # Load image
        img_path = os.path.join(
            data_root, split, 'samples', cam_key, cam_info['img_path']
        )
        try:
            img = np.array(Image.open(img_path).convert('RGB'))
        except Exception:
            img = np.zeros((480, 640, 3), dtype=np.uint8)
        img_h, img_w = img.shape[:2]

        ax_cam.imshow(img, aspect='auto')
        ax_cam.set_xlim(0, img_w)
        ax_cam.set_ylim(img_h, 0)   # image y-axis points down

        lidar2cam = cam_info['lidar2cam']   # 4×4
        cam2img   = cam_info['cam2img']     # 3×3

        # GT boxes — solid; red when missed (FN), class colour when matched
        for (*b, name), gt_lbl in zip(gt_boxes, gt_labels):
            corners = box_3d_corners(*b)
            color   = GT_FN_COLOR if gt_lbl == 'FN' \
                      else CLASS_COLORS.get(name, '#ffffff')
            lw      = 2.0 if gt_lbl == 'FN' else 1.5
            draw_box_on_image(ax_cam, corners, color,
                              lidar2cam, cam2img, img_w, img_h,
                              linestyle='-', linewidth=lw, alpha=0.9)

        # Pred boxes — dashed; coloured by error type
        for (*b, name, score), p_lbl in zip(pred_boxes, pred_labels):
            corners = box_3d_corners(*b)
            color   = PRED_ERROR_COLORS.get(p_lbl, '#ffffff')
            draw_box_on_image(ax_cam, corners, color,
                              lidar2cam, cam2img, img_w, img_h,
                              linestyle='--', linewidth=1.2, alpha=0.85)

        ax_cam.set_title(cam_lbl, color='#aaaaaa', fontsize=7, pad=2)

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches='tight',
                facecolor='#111111', edgecolor='none')
    plt.close(fig)
    print(f'  saved: {out_path}')


# ---------------------------------------------------------------------------
# Cross-model comparison figure
# ---------------------------------------------------------------------------

# Cameras shown in comparison rows (most informative views)
COMP_CAMS = ['front_left_camera', 'front_right_camera', 'left_camera']
COMP_LBLS = ['Front-L', 'Front-R', 'Left']


def render_comparison(token: str, label: str, rank: int,
                      sample: dict, model_preds: dict,
                      data_root: str, split: str,
                      available_models: list,
                      score_thr: float, range_m: float, out_path: str,
                      match_dist: float = 2.0, loc_dist: float = 4.0):
    """
    One row per model: [BEV | Front-L | Front-R | Left camera].
    GT is the same across models; pred coloured by error type.
    Row label (BEV title) coloured by MODEL_COLORS so models are
    immediately distinguishable.
    """
    lidar2ego = np.array(sample['lidar_points']['lidar2ego'])
    ego2lidar = np.linalg.inv(lidar2ego)

    # ── Shared GT boxes ──────────────────────────────────────────────────────
    gt_boxes = []
    for inst in sample['instances']:
        if inst.get('num_lidar_pts', 1) == 0:
            continue
        b    = inst['bbox_3d']
        name = IDX_TO_CLASS.get(inst['bbox_label_3d'], 'car')
        gt_boxes.append((*b, name))

    # ── Shared LiDAR point cloud ─────────────────────────────────────────────
    lidar_file = os.path.join(
        data_root, split, 'samples', 'middle_lidar',
        sample['lidar_points']['lidar_path']
    )
    try:
        pts = np.fromfile(lidar_file, dtype=np.float32).reshape(-1, 5)
    except Exception:
        pts = np.zeros((0, 5), dtype=np.float32)
    mask = (np.abs(pts[:, 0]) < range_m) & (np.abs(pts[:, 1]) < range_m)
    pts  = pts[mask]
    if len(pts) > 120_000:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), 120_000, replace=False)]

    # ── Shared camera images (same scene across models) ───────────────────────
    cam_imgs = {}
    cam_meta = {}
    for cam_key in COMP_CAMS:
        cam_info = sample['images'].get(cam_key)
        if cam_info is None:
            cam_imgs[cam_key] = None
            continue
        img_path = os.path.join(data_root, split, 'samples', cam_key,
                                cam_info['img_path'])
        try:
            cam_imgs[cam_key] = np.array(Image.open(img_path).convert('RGB'))
        except Exception:
            cam_imgs[cam_key] = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_meta[cam_key] = cam_info

    # ── Figure layout: n_models rows × 4 columns ─────────────────────────────
    n_models = len(available_models)
    row_h    = 0.88 / n_models
    margin   = 0.015
    col_x    = [0.01, 0.26, 0.51, 0.76]
    col_w    = [0.23, 0.24, 0.24, 0.22]

    fig = plt.figure(figsize=(24, 5.5 * n_models + 1.0), facecolor='#111111')

    # Build F1 summary for the header
    f1_parts = '   '.join(
        f'{m}: F1={model_preds.get(m) and "?" or "—"}'
        for m in available_models
    )

    fig.text(0.5, 0.995,
             f'Model comparison  |  {split}  |  #{rank}  [{label}]'
             f'   token={token[:28]}…',
             color='white', fontsize=9, ha='center', va='top')

    for ri, model in enumerate(available_models):
        y_bot  = 0.96 - (ri + 1) * row_h + margin
        ax_h   = row_h - 2 * margin
        m_col  = MODEL_COLORS.get(model, '#ffffff')

        # Build this model's pred boxes
        pred_boxes = []
        for pred in model_preds.get(model, []):
            if pred['detection_score'] < score_thr:
                continue
            cx, cy, cz, dx, dy, dz, yaw = pred_to_lidar(
                pred['translation'], pred['rotation'], pred['size'], ego2lidar
            )
            pred_boxes.append((cx, cy, cz, dx, dy, dz, yaw,
                               pred['detection_name'], pred['detection_score']))

        gt_labels, pred_labels = label_boxes_for_vis(
            gt_boxes, pred_boxes, match_dist, loc_dist
        )
        n_tp = sum(1 for l in pred_labels if l == 'TP')
        n_fn = sum(1 for l in gt_labels  if l == 'FN')
        n_fp = len(pred_labels) - n_tp

        # ── BEV ──────────────────────────────────────────────────────────────
        ax_bev = fig.add_axes([col_x[0], y_bot, col_w[0], ax_h])
        ax_bev.set_facecolor('#111111')

        if len(pts) > 0:
            z_norm = np.clip((pts[:, 2] + 3.0) / 5.0, 0, 1)
            ax_bev.scatter(pts[:, 0], pts[:, 1], c=z_norm, s=0.1,
                           cmap='plasma', alpha=0.4, linewidths=0, rasterized=True)

        for (*b, name), gt_lbl in zip(gt_boxes, gt_labels):
            color = GT_FN_COLOR if gt_lbl == 'FN' else CLASS_COLORS.get(name, '#ffffff')
            lw    = 2.5 if gt_lbl == 'FN' else 1.8
            draw_bev_box(ax_bev, b[0], b[1], b[3], b[4], b[6],
                         color, '-', lw, range_m)

        for (*b, name, score), p_lbl in zip(pred_boxes, pred_labels):
            color = PRED_ERROR_COLORS.get(p_lbl, '#ffffff')
            draw_bev_box(ax_bev, b[0], b[1], b[3], b[4], b[6],
                         color, '--', 1.5, range_m, alpha=0.85)
            ax_bev.text(b[0], b[1], f'{score:.2f}',
                        color=color, fontsize=4, ha='center', va='center')

        for r in [20, 40, 60]:
            if r <= range_m:
                ax_bev.add_patch(plt.Circle(
                    (0, 0), r, fill=False, color='#444444', lw=0.5, ls=':'
                ))
        ax_bev.plot(0, 0, 'w*', markersize=7, zorder=10)
        ax_bev.set_xlim(-range_m, range_m)
        ax_bev.set_ylim(-range_m, range_m)
        ax_bev.set_aspect('equal')
        ax_bev.tick_params(colors='#888888', labelsize=5)
        for sp in ax_bev.spines.values():
            sp.set_edgecolor('#444444')
        ax_bev.set_title(
            f'{model}   TP={n_tp}  FP={n_fp}  FN={n_fn}',
            color=m_col, fontsize=8, pad=3, fontweight='bold'
        )

        # ── Cameras ──────────────────────────────────────────────────────────
        for ci, (cam_key, cam_lbl) in enumerate(zip(COMP_CAMS, COMP_LBLS)):
            ax_cam = fig.add_axes([col_x[ci + 1], y_bot, col_w[ci + 1], ax_h])
            ax_cam.set_facecolor('#1a1a1a')
            ax_cam.set_xticks([]); ax_cam.set_yticks([])
            for sp in ax_cam.spines.values():
                sp.set_edgecolor(m_col if ci == 0 else '#333333')
                sp.set_linewidth(1.5 if ci == 0 else 0.5)

            img = cam_imgs.get(cam_key)
            if img is None:
                ax_cam.text(0.5, 0.5, cam_lbl, color='#555555',
                            ha='center', va='center',
                            transform=ax_cam.transAxes, fontsize=8)
                continue

            img_h, img_w = img.shape[:2]
            ax_cam.imshow(img, aspect='auto')
            ax_cam.set_xlim(0, img_w)
            ax_cam.set_ylim(img_h, 0)

            meta = cam_meta[cam_key]
            l2c  = meta['lidar2cam']
            c2i  = meta['cam2img']

            for (*b, name), gt_lbl in zip(gt_boxes, gt_labels):
                corners = box_3d_corners(*b)
                color   = GT_FN_COLOR if gt_lbl == 'FN' \
                          else CLASS_COLORS.get(name, '#ffffff')
                lw      = 2.0 if gt_lbl == 'FN' else 1.5
                draw_box_on_image(ax_cam, corners, color, l2c, c2i,
                                  img_w, img_h, '-', lw, 0.9)

            for (*b, name, score), p_lbl in zip(pred_boxes, pred_labels):
                corners = box_3d_corners(*b)
                color   = PRED_ERROR_COLORS.get(p_lbl, '#ffffff')
                draw_box_on_image(ax_cam, corners, color, l2c, c2i,
                                  img_w, img_h, '--', 1.2, 0.85)

            # Model label on left camera column only; cam name always shown
            title = f'{model} | {cam_lbl}' if ci == 0 else cam_lbl
            ax_cam.set_title(title, color=m_col if ci == 0 else '#888888',
                             fontsize=7, pad=2)

    # ── Shared legend (bottom of figure) ─────────────────────────────────────
    legend_items = []
    for err, lbl in [('TP',  'Pred TP'),
                     ('Cls', 'Pred Cls'),
                     ('Loc', 'Pred Loc'),
                     ('Bkg', 'Pred Bkg (FP)')]:
        legend_items.append(Line2D([0], [0], color=PRED_ERROR_COLORS[err],
                                   ls='--', lw=1.5, label=lbl))
    legend_items.append(mpatches.Patch(facecolor='none', edgecolor=GT_FN_COLOR,
                                       lw=2, label='GT Missed (FN)'))
    for m in available_models:
        legend_items.append(Line2D([0], [0], color=MODEL_COLORS.get(m, '#fff'),
                                   lw=2, label=f'[{m}]'))
    fig.legend(handles=legend_items, loc='lower center', ncol=len(legend_items),
               fontsize=7, facecolor='#2a2a2a', edgecolor='#555555',
               framealpha=0.9, labelcolor='white',
               bbox_to_anchor=(0.5, 0.0))

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches='tight',
                facecolor='#111111', edgecolor='none')
    plt.close(fig)
    print(f'  saved: {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Human-readable label shown in figure title for each selection category
CATEGORY_LABELS = {
    'good_tp_rich':   'GOOD — high recall',
    'bad_fn_far':     'BAD  — missed at range (40–60 m)',
    'bad_fn_sparse':  'BAD  — missed sparse/occluded objects',
    'bad_fp_bkg':     'BAD  — background false positives',
    'bad_cls_error':  'BAD  — class confusion',
    'bad_overall':    'BAD  — worst overall F1',
    'barrier_good':   'Barrier — best detection',
    'barrier_bad':    'Barrier — most misses (FN)',
}

COMP_CATEGORY_LABELS = {
    'model_diverge': 'Cross-model — biggest performance gap',
    'all_good':      'Cross-model — all models succeed',
    'all_bad':       'Cross-model — all models fail',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--stats',          default=None,
                   help='Path to sample_stats JSON. Defaults to '
                        'sample_stats_barrier.json (--barrier-focus) '
                        'or sample_stats.json.')
    p.add_argument('--results-root',   default='work_dirs/case_analysis')
    p.add_argument('--data-root',      default='data/nuscenes-working')
    p.add_argument('--out-dir',        default=None,
                   help='Output directory. Defaults to vis_barrier/ or vis/.')
    p.add_argument('--score-thr',      type=float, default=0.3)
    p.add_argument('--range-m',        type=float, default=60.0)
    p.add_argument('--match-dist',     type=float, default=2.0,
                   help='BEV centre distance (m) for TP matching')
    p.add_argument('--loc-dist',       type=float, default=4.0,
                   help='Extended distance to classify Loc vs Bkg errors')
    p.add_argument('--workers',        type=int,   default=4,
                   help='Parallel render workers (1 = serial for debugging)')
    p.add_argument('--skip-existing',  action='store_true',
                   help='Skip tokens whose output PNG already exists')
    p.add_argument('--barrier-focus',  action='store_true',
                   help='Work-zone mode: load barrier-focused stats and write '
                        'output under vis_barrier/. Pair with '
                        'sample_selector --barrier-focus to restrict analysis '
                        'to scenes containing barrier GT.')
    p.add_argument('--models',         nargs='+',  default=MODELS)
    p.add_argument('--splits',         nargs='+',  default=SPLITS)
    p.add_argument('--categories',     nargs='+',  default=None,
                   help='Which per-model categories to render. '
                        'Default: all keys in CATEGORY_LABELS.')
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve path defaults that depend on --barrier-focus
    base = args.results_root
    if args.stats is None:
        fname = 'sample_stats_barrier.json' if args.barrier_focus \
                else 'sample_stats.json'
        args.stats = os.path.join(base, fname)
    if args.out_dir is None:
        args.out_dir = os.path.join(
            base, 'vis_barrier' if args.barrier_focus else 'vis'
        )
    if args.categories is None:
        args.categories = list(CATEGORY_LABELS.keys())

    mode_tag = ' [WORK-ZONE / barrier-focus]' if args.barrier_focus else ''
    print(f'Stats : {args.stats}{mode_tag}')
    print(f'Output: {args.out_dir}')

    with open(args.stats) as f:
        stats = json.load(f)

    single_tasks     = []   # render_sample()
    comparison_tasks = []   # render_comparison()

    for split in args.splits:
        gt_map = load_gt_map(args.data_root, split)

        # ── Per-model single tasks ────────────────────────────────────────────
        for model in args.models:
            split_stats = stats.get(split, {}).get(model)
            if split_stats is None:
                print(f'[{model}/{split}] not in stats — skipping')
                continue

            preds_map  = load_preds_map(args.results_root, model, split)
            sel_tokens = split_stats.get('selected_tokens', {})
            print(f'[{model} / {split}] collecting single tasks …')

            for category in args.categories:
                tokens = sel_tokens.get(category, [])
                if not tokens:
                    continue
                label = CATEGORY_LABELS.get(category, category)
                for rank, token in enumerate(tokens, 1):
                    sample = gt_map.get(token)
                    if sample is None:
                        continue
                    out_path = os.path.join(
                        args.out_dir, model, split, category,
                        f'{rank:02d}_{token[:8]}.png'
                    )
                    if args.skip_existing and os.path.exists(out_path):
                        continue
                    single_tasks.append(dict(
                        token=token, label=label, rank=rank,
                        sample=sample,
                        sample_preds=preds_map.get(token, []),
                        data_root=args.data_root, split=split,
                        model=model, score_thr=args.score_thr,
                        range_m=args.range_m, out_path=out_path,
                        match_dist=args.match_dist, loc_dist=args.loc_dist,
                    ))

        # ── Cross-model comparison tasks ──────────────────────────────────────
        cross_model = stats.get(split, {}).get('cross_model')
        if cross_model:
            # Load predictions for every available model in this split
            all_preds = {}
            for model in args.models:
                try:
                    all_preds[model] = load_preds_map(args.results_root, model, split)
                except Exception:
                    pass
            available_models = [m for m in args.models if m in all_preds]

            if len(available_models) >= 2:
                print(f'[cross_model / {split}] collecting comparison tasks …')
                for cat_key, cat_label in COMP_CATEGORY_LABELS.items():
                    entries = cross_model.get(cat_key, [])
                    for rank, entry in enumerate(entries, 1):
                        token  = entry['token']
                        sample = gt_map.get(token)
                        if sample is None:
                            continue
                        out_path = os.path.join(
                            args.out_dir, 'cross_model', split, cat_key,
                            f'{rank:02d}_{token[:8]}.png'
                        )
                        if args.skip_existing and os.path.exists(out_path):
                            continue
                        comparison_tasks.append(dict(
                            token=token, label=cat_label, rank=rank,
                            sample=sample,
                            model_preds={m: all_preds[m].get(token, [])
                                         for m in available_models},
                            data_root=args.data_root, split=split,
                            available_models=available_models,
                            score_thr=args.score_thr, range_m=args.range_m,
                            out_path=out_path,
                            match_dist=args.match_dist, loc_dist=args.loc_dist,
                        ))

    total = len(single_tasks) + len(comparison_tasks)
    print(f'\nRendering {total} panels  '
          f'({len(single_tasks)} single, {len(comparison_tasks)} comparison, '
          f'workers={args.workers}) …')

    if args.workers == 1:
        for t in single_tasks:
            render_sample(**t)
        for t in comparison_tasks:
            render_comparison(**t)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {}
            for t in single_tasks:
                futures[executor.submit(render_sample, **t)] = t['out_path']
            for t in comparison_tasks:
                futures[executor.submit(render_comparison, **t)] = t['out_path']
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    print(f'  ERROR {futures[fut]}: {exc}')

    print('\nDone.')


if __name__ == '__main__':
    main()
