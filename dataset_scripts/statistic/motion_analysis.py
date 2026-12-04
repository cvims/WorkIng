# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
motion_analysis.py

Per-class motion statistics for NPC vehicles and the ego vehicle, comparing
WorkIng-Highway (Day) vs. DrivIng (Day).

Metrics computed per track step (consecutive annotation frames):
  speed            m/s → km/h  from Δposition_xy / Δt
  acceleration     m/s²        from Δspeed / Δt
  angular_velocity deg/s       from Δorientation / Δt  (yaw rate)

NPC data source: raw annotation JSON tracks (per-track sequential positions)
  WorkIng  $HIGHWAY_DATASET_ROOT/labels/ci_day_1706.json
  DrivIng  $HIGHWAY_DATASET_ROOT/labels/di_day_1706.json

Ego data source: vehicle_state JSON files (via timesync CSV)
  $HIGHWAY_DATASET_ROOT/vehicle_state/{ds}/{split}/

Output: one PNG/PDF per vehicle class + one for ego vehicle (saved to statistic/tmp/)
Vehicle classes: Car (incl. Van), Truck, Trailer, Bus, Motorcycle
Excluded: Pedestrian, Cyclist, Barrier, E-Scooter, Other, Animal
"""

import os
import sys
import csv
import json

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from statistic.figure_utils import (
    DRIVING_COLOR_PALETTE_PRIMARY,
    DRIVING_COLOR_PALETTE_SECONDARY,
    OUT_DIR,
    apply_latex_style,
    save_figure,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_LBL_BASE = '$HIGHWAY_DATASET_ROOT/labels'
_VS_BASE  = '$HIGHWAY_DATASET_ROOT/vehicle_state'

# Ordered dict: defines the 4 scenarios, their display labels, colors, and paths.
DATASETS = {
    'working_day':   {
        'label':  'W-Day',
        'color':  DRIVING_COLOR_PALETTE_PRIMARY['Day'],
        'ann':    f'{_LBL_BASE}/ci_day_1706.json',
        'ts_dir': f'{_VS_BASE}/working/day',
    },
    'working_night': {
        'label':  'W-Night',
        'color':  DRIVING_COLOR_PALETTE_SECONDARY['Day'],
        'ann':    f'{_LBL_BASE}/ci_night_2506.json',
        'ts_dir': f'{_VS_BASE}/working/night',
    },
    'driving_day':   {
        'label':  'D-Day',
        'color':  DRIVING_COLOR_PALETTE_PRIMARY['Night'],
        'ann':    f'{_LBL_BASE}/di_day_1706.json',
        'ts_dir': f'{_VS_BASE}/driving/di_day',
    },
    'driving_night': {
        'label':  'D-Night',
        'color':  DRIVING_COLOR_PALETTE_SECONDARY['Night'],
        'ann':    f'{_LBL_BASE}/di_night_2506.json',
        'ts_dir': f'{_VS_BASE}/driving/di_night',
    },
}

# Flat per-dataset lookups used by the extract/load functions
ANNOTATION_FILES = {k: v['ann']    for k, v in DATASETS.items()}
TIMESYNC_DIRS    = {k: v['ts_dir'] for k, v in DATASETS.items()}

# Raw annotation object_type → canonical class label (excluded classes → None)
CLASS_MAP = {
    'Car':              'Car',
    'Van':              'Van',
    'Truck':            'Truck',
    'OtherVehicle':     'Truck',
    'Trailer':          None,        # excluded — follows truck dynamics
    'Bus':              'Bus',
    'Motorcycle':       'Motorcycle',
    'E-Scooter':        None,        # excluded
    'Cyclist':          None,
    'Pedestrian':       None,
    'OtherPedestrian':  None,
    'Animal':           None,
    'Other':            None,
}

VEHICLE_CLASSES = ['Car', 'Van', 'Truck', 'Bus', 'Motorcycle']

# Physical plausibility filters
MAX_SPEED_KMH   = 200.0    # km/h
MAX_ACC_MS2     = 8.0      # m/s²
MAX_ANG_VEL_DEG = 45.0     # deg/s
MIN_DT_S        = 0.05     # ignore gaps < 50 ms (duplicate timestamps)
MAX_DT_S        = 0.5      # ignore gaps > 500 ms (annotation gap)
MIN_TRACK_STEPS = 3        # minimum consecutive steps per track

PALETTE_P = {k: v['color'] for k, v in DATASETS.items()}

FONT_SIZE = 16


# ---------------------------------------------------------------------------
# NPC motion extraction from raw annotation JSON
# ---------------------------------------------------------------------------

def extract_npc_motion(annotation_path: str) -> dict[str, dict]:
    """
    Parse annotation tracks and compute per-step speed, acceleration,
    and angular velocity for each vehicle class.

    Returns:
        {class_name: {'speed_kmh': array, 'acc_ms2': array, 'ang_vel_degs': array}}
    """
    with open(annotation_path) as f:
        data = json.load(f)

    result = {cls: {'speed_kmh': [], 'acc_ms2': [], 'ang_vel_degs': []}
              for cls in VEHICLE_CLASSES}

    for track in data['tracks']:
        cls = CLASS_MAP.get(track['object_type'])
        if cls is None:
            continue

        ts   = np.array(track['timestamps'], dtype=np.float64)  # nanoseconds
        pos  = np.array(track['positions'])                      # (N, 3)  x,y,z metres
        yaw  = np.array(track['orientations'], dtype=np.float64) # (N,) radians

        if len(ts) < MIN_TRACK_STEPS + 1:
            continue

        dt_s = np.diff(ts) * 1e-9                               # seconds

        # valid step mask
        valid = (dt_s >= MIN_DT_S) & (dt_s <= MAX_DT_S)
        if valid.sum() < MIN_TRACK_STEPS:
            continue

        # planar displacement → speed
        dx = np.diff(pos[:, 0])
        dy = np.diff(pos[:, 1])
        speed_ms  = np.sqrt(dx**2 + dy**2) / np.where(dt_s > 0, dt_s, np.inf)
        speed_kmh = speed_ms * 3.6

        # acceleration (central: between consecutive speed steps)
        # acc[i] = (speed[i+1] - speed[i]) / ((dt[i+1]+dt[i])/2)
        acc_ms2 = np.full(len(speed_ms), np.nan)
        for i in range(1, len(speed_ms) - 1):
            if valid[i] and valid[i - 1]:
                dt_avg = (dt_s[i] + dt_s[i - 1]) / 2.0
                acc_ms2[i] = (speed_ms[i] - speed_ms[i - 1]) / dt_avg

        # yaw rate (handle ±π wraparound)
        dyaw = np.diff(yaw)
        dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
        ang_vel_rads = dyaw / np.where(dt_s > 0, dt_s, np.inf)
        ang_vel_degs = np.degrees(ang_vel_rads)

        # apply filters and collect
        for i in range(len(dt_s)):
            if not valid[i]:
                continue
            sp = speed_kmh[i]
            if 0 <= sp <= MAX_SPEED_KMH:
                result[cls]['speed_kmh'].append(sp)

            if not np.isnan(acc_ms2[i]) and abs(acc_ms2[i]) <= MAX_ACC_MS2:
                result[cls]['acc_ms2'].append(acc_ms2[i])

            av = ang_vel_degs[i]
            if abs(av) <= MAX_ANG_VEL_DEG:
                result[cls]['ang_vel_degs'].append(av)

    return {cls: {k: np.array(v) for k, v in metrics.items()}
            for cls, metrics in result.items()}


# ---------------------------------------------------------------------------
# Ego motion from timesync + vehicle_state
# ---------------------------------------------------------------------------

def load_ego_motion(timesync_dir: str) -> dict:
    """
    Load consecutive vehicle_state entries via timesync and compute
    ego speed, acceleration, and yaw rate (angular velocity).
    """
    csv_path = os.path.join(timesync_dir, 'timesync_info.csv')
    vs_dir   = os.path.join(timesync_dir, 'vehicle_state')

    if not os.path.isdir(vs_dir):
        print(f'  WARNING: vehicle_state dir not found — {vs_dir} — skipping ego.')
        empty = np.array([])
        return {'speed_kmh': empty, 'acc_ms2': empty, 'ang_vel_degs': empty}

    with open(csv_path, newline='') as f:
        rows = {r[0]: r[1:] for r in csv.reader(f)}

    ts_ns_list = [int(v) for v in rows['timestamp_nanoseconds'] if v]
    vs_files   = [v for v in rows['vehicle_state'] if v]
    pairs = sorted(zip(ts_ns_list, vs_files), key=lambda p: p[0])

    n      = len(pairs)
    pos_x  = np.empty(n)
    pos_y  = np.empty(n)
    yaw    = np.empty(n)
    ts_sec = np.empty(n)

    print(f'  loading {n} vehicle_state entries ...')
    for i, (ts_ns, vs_file) in enumerate(pairs):
        with open(os.path.join(vs_dir, vs_file)) as f:
            d = json.load(f)
        pos_x[i]  = d['ins_pos_rel_x']
        pos_y[i]  = d['ins_pos_rel_y']
        yaw[i]    = d['ins_yaw']           # degrees
        ts_sec[i] = ts_ns * 1e-9

    dt   = np.diff(ts_sec)
    valid = (dt >= MIN_DT_S) & (dt <= MAX_DT_S)

    dx = np.diff(pos_x)
    dy = np.diff(pos_y)
    speed_ms  = np.sqrt(dx**2 + dy**2) / np.where(dt > 0, dt, np.inf)
    speed_kmh = speed_ms * 3.6

    # acceleration
    acc_ms2 = np.full(len(speed_ms), np.nan)
    for i in range(1, len(speed_ms) - 1):
        if valid[i] and valid[i - 1]:
            dt_avg = (dt[i] + dt[i - 1]) / 2.0
            acc_ms2[i] = (speed_ms[i] - speed_ms[i - 1]) / dt_avg

    # yaw rate (deg/s); ins_yaw is in degrees
    dyaw = np.diff(yaw)
    dyaw = (dyaw + 180) % 360 - 180
    ang_vel_degs = dyaw / np.where(dt > 0, dt, np.inf)

    # apply filters
    mask_sp  = valid & (speed_kmh >= 0) & (speed_kmh <= MAX_SPEED_KMH)
    mask_acc = valid & ~np.isnan(acc_ms2) & (np.abs(acc_ms2) <= MAX_ACC_MS2)
    mask_av  = valid & (np.abs(ang_vel_degs) <= MAX_ANG_VEL_DEG)

    return {
        'speed_kmh':    speed_kmh[mask_sp],
        'acc_ms2':      acc_ms2[mask_acc],
        'ang_vel_degs': ang_vel_degs[mask_av],
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

# WACV double-column full text width ≈ 7.16 in; use 7.0 for safety
WACV_WIDTH   = 7.0
WACV_HEIGHT  = 3.0
PLOT_FS      = 11   # axis/tick font size for paper figures

NPC_LABELS    = VEHICLE_CLASSES
GROUP_SPACING = 3       # wider to accommodate 4 violins per group
N_DS          = len(DATASETS)
VIO_SEP       = 0.40    # spacing between adjacent violin centres within a group
VIO_WIDTH     = 0.35    # violin body width
VIO_OFFSETS   = np.linspace(-(N_DS - 1) / 2, (N_DS - 1) / 2, N_DS) * VIO_SEP
NPC_CENTRES   = np.arange(len(VEHICLE_CLASSES)) * GROUP_SPACING


def _boxplot_props(color: str) -> dict:
    return dict(
        patch_artist=True,
        boxprops=dict(facecolor=color, alpha=0.75, linewidth=0.7),
        medianprops=dict(color='black', linewidth=1.4),
        whiskerprops=dict(linewidth=0.7),
        capprops=dict(linewidth=0.7),
        flierprops=dict(marker='.', markersize=1.2, alpha=0.25,
                        markerfacecolor=color, markeredgewidth=0),
    )


def _draw_violins(ax, all_arrays: dict, centres=None, labels=None):
    """Draw violin plots for all datasets at `centres`.

    all_arrays: {ds_key: [array_per_group, ...]}  — same order as DATASETS.
    """
    if centres is None:
        centres = NPC_CENTRES
    if labels is None:
        labels = NPC_LABELS

    for (ds_key, ds_cfg), offset in zip(DATASETS.items(), VIO_OFFSETS):
        arrays = all_arrays[ds_key]
        color  = ds_cfg['color']
        pos    = centres + offset
        safe   = [a if len(a) > 1 else np.array([0.0, 0.0]) for a in arrays]

        vp = ax.violinplot(safe, positions=pos, widths=VIO_WIDTH,
                           showmedians=True, showextrema=False)
        for pc in vp['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.72)
            pc.set_linewidth(0.4)
        vp['cmedians'].set_color('black')
        vp['cmedians'].set_linewidth(1.5)

        ax.plot([], [], color=color, linewidth=5, alpha=0.75, label=ds_cfg['label'])

    ax.set_xticks(centres)
    ax.set_xticklabels(labels, fontsize=PLOT_FS, rotation=0, ha='center')
    for c in centres[:-1]:
        ax.axvline(c + GROUP_SPACING / 2, color='lightgray',
                   linewidth=0.5, linestyle='--')


# ---------------------------------------------------------------------------
# Per-metric figures — one WACV single-column figure per metric
# ---------------------------------------------------------------------------

# WACV single-column width ≈ 3.3 in
WACV_COL = 3.3

PANELS = [
    ('speed_kmh',    'Speed (km/h)',      'motion_speed',  False, (0, 200)),
    ('acc_ms2',      r'Acc. (m/s$^2$)',   'motion_acc',    True,  None),
    ('ang_vel_degs', 'Ang. vel. (deg/s)', 'motion_angvel', True,  (-10, 10)),
]


def plot_motion_figure(ego: dict, npc: dict, out_dir: str) -> None:
    """Save one single-column violin figure per metric."""
    apply_latex_style(PLOT_FS)

    ALL_LABELS  = ['Ego'] + list(VEHICLE_CLASSES)
    all_centres = np.arange(len(ALL_LABELS)) * GROUP_SPACING

    for key, ylabel, stem, zero_line, ylim in PANELS:
        fig, ax = plt.subplots(figsize=(WACV_WIDTH, 2.6), constrained_layout=True)

        all_arrays = {
            ds_key: [ego[ds_key][key]] + [npc[ds_key][c][key] for c in VEHICLE_CLASSES]
            for ds_key in DATASETS
        }

        _draw_violins(ax, all_arrays, centres=all_centres, labels=ALL_LABELS)

        if ylim:
            ax.set_ylim(*ylim)
        else:
            combined = np.concatenate([a for arrs in all_arrays.values() for a in arrs])
            combined = combined[np.isfinite(combined)]
            if len(combined):
                lo, hi = np.percentile(combined, [2, 98])
                pad = (hi - lo) * 0.1
                ax.set_ylim(lo - pad, hi + pad)

        ax.axvline(all_centres[0] + GROUP_SPACING / 2, color='gray',
                   linewidth=0.8, linestyle=':')
        if zero_line:
            ax.axhline(0, color='gray', linewidth=0.7, linestyle='--')

        ax.set_ylabel(ylabel, fontsize=PLOT_FS)
        ax.tick_params(axis='y', labelsize=PLOT_FS - 1)
        ax.legend(fontsize=PLOT_FS - 2, loc='upper right',
                  handlelength=1.2, borderpad=0.4, ncol=2)

        paths = [os.path.join(out_dir, f'{stem}.{ext}')
                 for ext in ('svg', 'pdf', 'png')]
        save_figure(paths, ylabel)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Ego figure — compact single-column (3 metrics, 1 row)
# ---------------------------------------------------------------------------

def plot_ego_figure(ego: dict, save_paths: list) -> None:
    """Compact 3-panel ego violin figure at single-column width."""
    apply_latex_style(PLOT_FS)
    fig, axes = plt.subplots(1, 3, figsize=(WACV_WIDTH / 2, 2.8),
                             constrained_layout=True)

    METRICS = [
        ('speed_kmh',    'Speed (km/h)',      False),
        ('acc_ms2',      r'Acc. (m/s$^2$)',   True),
        ('ang_vel_degs', 'Ang. vel. (deg/s)', True),
    ]
    ego_centres = np.array([0.0])

    for ax, (key, ylabel, zero_line) in zip(axes, METRICS):
        _draw_violins(
            ax,
            [ego['working'][key]],
            [ego['driving'][key]],
            centres=ego_centres,
            labels=['Ego'],
        )
        if zero_line:
            ax.axhline(0, color='gray', linewidth=0.7, linestyle='--')
        ax.set_ylabel(ylabel, fontsize=PLOT_FS - 1)
        ax.tick_params(axis='y', labelsize=PLOT_FS - 2)
        ax.set_xlim(-1.0, 1.0)
        if ax is axes[0]:
            ax.legend(fontsize=PLOT_FS - 3, loc='upper right',
                      handlelength=1.0, borderpad=0.3)

    fig.suptitle('Ego vehicle motion', fontsize=PLOT_FS + 1)
    save_figure(save_paths, 'Ego motion')


# ---------------------------------------------------------------------------
# Robust statistics
# ---------------------------------------------------------------------------

def robust_stats(arr: np.ndarray) -> dict:
    """Return robust descriptive statistics for a 1-D array."""
    if len(arr) == 0:
        return {k: float('nan') for k in
                ('n', 'median', 'mad', 'q1', 'q3', 'iqr',
                 'p5', 'p95', 'mean', 'std', 'pct_gt20')}
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    mad = np.median(np.abs(arr - med))
    return {
        'n':        len(arr),
        'mean':     float(np.mean(arr)),
        'std':      float(np.std(arr)),
        'median':   float(med),
        'mad':      float(mad),
        'q1':       float(q1),
        'q3':       float(q3),
        'iqr':      float(q3 - q1),
        'p5':       float(np.percentile(arr, 5)),
        'p95':      float(np.percentile(arr, 95)),
        'pct_gt20': float(100 * np.mean(np.abs(arr) > 20)),
    }


# ---------------------------------------------------------------------------
# Summary table (print + save as txt) and CSV export
# ---------------------------------------------------------------------------

def _fmt_cell(s: dict, key_med: str, key_mad: str, key_p95: str,
              fmt: str = '.1f') -> str:
    if np.isnan(s['median']):
        return f'{"—":>26}'
    return (f'med={s[key_med]:{fmt}}  MAD={s[key_mad]:{fmt}}'
            f'  p95={s[key_p95]:{fmt}}')


def print_summary(ego: dict, npc: dict, save_path: str = None) -> None:
    lines = []
    sep   = '=' * 120
    ds_keys = list(DATASETS.keys())
    col_w = 26

    header = f'\n{"Class":<14}  {"Metric":<16}' + ''.join(
        f'  {DATASETS[k]["label"]:>{col_w}}' for k in ds_keys)
    lines += [sep, header, sep]

    METRIC_ROWS = [
        ('speed_kmh',    'speed km/h',    '.1f'),
        ('acc_ms2',      'acc m/s²',      '.2f'),
        ('ang_vel_degs', 'ang_vel deg/s', '.2f'),
    ]

    def add_class(cls_label, data_by_ds):
        lines.append('')
        for i, (key, metric_label, fmt) in enumerate(METRIC_ROWS):
            label = cls_label if i == 0 else ''
            row = f'{label:<14}  {metric_label:<16}'
            for k in ds_keys:
                s = robust_stats(data_by_ds[k][key])
                row += '  ' + _fmt_cell(s, 'median', 'mad', 'p95', fmt).rjust(col_w)
            lines.append(row)

    def ego_data(ds): return {m: ego[ds][m]
                              for m in ('speed_kmh', 'acc_ms2', 'ang_vel_degs')}
    add_class('Ego', {k: ego_data(k) for k in ds_keys})
    for cls in VEHICLE_CLASSES:
        add_class(cls, {k: npc[k][cls] for k in ds_keys})

    lines.append('\n' + sep)
    text = '\n'.join(lines)
    print(text)

    if save_path:
        with open(save_path, 'w') as f:
            f.write(text + '\n')
        print(f'Table saved: {save_path}')


def save_csv(ego: dict, npc: dict, csv_path: str) -> None:
    """Export full robust statistics to CSV (one row per dataset × class × metric)."""
    import csv as _csv

    METRIC_KEYS = [
        ('speed_kmh',    'speed_kmh'),
        ('acc_ms2',      'acc_ms2'),
        ('ang_vel_degs', 'ang_vel_degs'),
    ]
    STAT_COLS = ['n', 'mean', 'std', 'median', 'mad', 'q1', 'q3', 'iqr',
                 'p5', 'p95', 'pct_gt20']

    rows = []
    for ds in DATASETS:
        ego_data = {k: ego[ds][k] for k in ('speed_kmh', 'acc_ms2', 'ang_vel_degs')}
        for metric_key, metric_label in METRIC_KEYS:
            s = robust_stats(ego_data[metric_key])
            rows.append({'dataset': ds, 'class': 'Ego', 'metric': metric_label, **s})
        for cls in VEHICLE_CLASSES:
            for metric_key, metric_label in METRIC_KEYS:
                s = robust_stats(npc[ds][cls][metric_key])
                rows.append({'dataset': ds, 'class': cls, 'metric': metric_label, **s})

    fieldnames = ['dataset', 'class', 'metric'] + STAT_COLS
    with open(csv_path, 'w', newline='') as f:
        writer = _csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: (f'{v:.4f}' if isinstance(v, float) else v)
                           for k, v in r.items()} for r in rows])
    print(f'CSV saved:   {csv_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- NPC motion ---
    npc = {}
    for ds_key, cfg in DATASETS.items():
        print(f'Extracting NPC motion — {ds_key} ...')
        npc[ds_key] = extract_npc_motion(cfg['ann'])
        for cls in VEHICLE_CLASSES:
            n = len(npc[ds_key][cls]['speed_kmh'])
            print(f'  {cls}: {n:,} steps')

    # --- ego motion ---
    ego = {}
    for ds_key, cfg in DATASETS.items():
        print(f'\nExtracting ego motion — {ds_key} ...')
        ego[ds_key] = load_ego_motion(cfg['ts_dir'])

    print_summary(ego, npc,
                  save_path=os.path.join(OUT_DIR, 'motion_summary_table.txt'))
    save_csv(ego, npc,
             csv_path=os.path.join(OUT_DIR, 'motion_stats.csv'))

    # --- one single-column figure per metric ---
    plot_motion_figure(ego, npc, OUT_DIR)

    print(f'\nDone. 3 figures + summary table saved to: {OUT_DIR}')
