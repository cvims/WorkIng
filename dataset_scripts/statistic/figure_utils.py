# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
from copy import deepcopy
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator


OUT_DIR_NAME = 'tmp'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, OUT_DIR_NAME)


DRIVING_COLOR_PALETTE_PRIMARY = dict(
    Day='#B6E8B0',
    Dusk='#F7B6B2',
    Night='#AED7F0'
)

DRIVING_COLOR_PALETTE_SECONDARY = dict(
    Day='#4C8B44',
    Dusk='#B23A32',
    Night='#3478A5'
)

OBJECT_CLASSES_ORDERED = [
    'Car',
    'Van',
    'Bus',
    'Truck',
    'Trailer',
    # 'OtherVehicle',
    'Cyclist',
    'Motorcycle',
    'E-Scooter',
    'Pedestrian',
    'OtherPedestrian',
    'Animal',
    'Other'
]


def object_class_name_converter(name: str):
    name = name.replace(' ', '').replace('-', '').replace('_', '').lower()
    idx = OBJECT_CLASSES_ORDERED_UNFORMATTED.index(name)
    return OBJECT_CLASSES_ORDERED[idx]


def create_unformatted_object_classes(name: str):
    return name.replace(' ', '').replace('-', '').replace('_', '').lower()


OBJECT_CLASSES_ORDERED_UNFORMATTED = [
    create_unformatted_object_classes(n) for n in OBJECT_CLASSES_ORDERED
]


def create_empty_object_class_dict(instance):
    return {k: deepcopy(instance) for k in OBJECT_CLASSES_ORDERED}


def thousands_formatter(x, pos):
    val = x / 1000
    if val.is_integer():
        return f"{int(val)}k"
    else:
        return f"{val:.1f}k"


# ---------------------------------------------------------------------------
# Shared style / IO helpers
# ---------------------------------------------------------------------------

def apply_latex_style(font_size=18):
    """Apply consistent LaTeX-based matplotlib style."""
    plt.rcParams.update({
        'text.usetex': True,
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'axes.labelsize': f'{font_size}',
        'axes.titlesize': f'{font_size}',
        'xtick.labelsize': f'{font_size}',
        'ytick.labelsize': f'{font_size}',
        'legend.fontsize': f'{font_size}',
    })


def save_figure(save_paths, print_prefix='Figure'):
    """Save current figure to all paths and close."""
    for save_path in save_paths:
        dir_path = os.path.dirname(save_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        plt.savefig(save_path)
        print(f'{print_prefix} saved to:', save_path)
    plt.close()


def fix_xticklabel_rotation(ax):
    """Apply consistent 45-degree right-aligned x-tick label style."""
    for label in ax.get_xticklabels():
        label.set_ha('right')
        label.set_rotation(45)
        label.set_x(label.get_position()[0] + 0.1)
        label.set_y(label.get_position()[1] + 0.02)


# ---------------------------------------------------------------------------
# Shared plot primitives
# ---------------------------------------------------------------------------

class VividNormalize(Normalize):
    """Normalize to [0.1, 0.9] so the ocean colormap stays vivid."""
    def __call__(self, value, clip=None):
        normalized = super().__call__(value, clip)
        return 0.1 + 0.7 * normalized


def weighted_avg(counts, centers):
    total = np.sum(counts)
    if total == 0:
        return 0
    return np.sum(counts * centers) / total


def plot_avg_per_class(
    plot_content,
    plot_names,
    text_colors,
    save_paths,
    y_label,
    figsize=(8, 4),
    use_thousands_formatter=False,
):
    """Bar chart of per-class averages with ocean colormap.

    Shared by points_per_class.py and track_lengths.py.

    Args:
        plot_content: list of dicts {object_class: [values]}
        plot_names: dataset names (one per entry in plot_content)
        text_colors: annotation text colors (one per dataset)
        save_paths: output file paths
        y_label: y-axis label
        use_thousands_formatter: apply 'k' suffix to y-axis and colorbar
    """
    font_size = int(plt.rcParams.get('axes.labelsize', 18))
    object_classes = OBJECT_CLASSES_ORDERED
    num_classes = len(object_classes)
    num_datasets = len(plot_content)

    per_dataset_avg = np.zeros((num_datasets, num_classes))
    overall_avg = np.zeros(num_classes)
    for j, obj_class in enumerate(object_classes):
        vals_all = []
        for i, content in enumerate(plot_content):
            vals = content[obj_class]
            per_dataset_avg[i, j] = np.mean(vals) if vals else 0
            vals_all.extend(vals)
        overall_avg[j] = np.mean(vals_all) if vals_all else 0

    fig, ax = plt.subplots(figsize=figsize)

    vmin, vmax = 0, max(overall_avg)
    cmap = plt.get_cmap("ocean")
    vivid_norm = VividNormalize(vmin=vmin, vmax=vmax)
    colors = cmap(vivid_norm(overall_avg))

    bars = ax.bar(object_classes, overall_avg, color=colors, width=1.0)

    line_spacing = max(overall_avg) * 0.125
    for j, bar in enumerate(bars):
        for i in range(num_datasets):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + i * line_spacing,
                f"{int(per_dataset_avg[i, j])}",
                color=text_colors[i],
                ha='center', va='bottom', fontsize=font_size,
            )

    max_bar_height = max(overall_avg)
    ax.set_ylim([0, max_bar_height + num_datasets * line_spacing * 1.3])
    ax.margins(x=0.00)

    ax.set_xticks(np.arange(num_classes))
    ax.set_xticklabels(object_classes, rotation=45, ha='right')
    fix_xticklabel_rotation(ax)

    ax.set_ylabel(y_label)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=vivid_norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.01, fraction=0.02)
    cbar.ax.set_ylim(0, max_bar_height)
    if use_thousands_formatter:
        cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(thousands_formatter))

    legend_handles = [
        mpatches.Patch(color=text_colors[i], label=plot_names[i])
        for i in range(num_datasets)
    ]
    ax.legend(
        handles=legend_handles,
        loc='upper right',
        ncol=len(legend_handles),
        columnspacing=0.5,
        handletextpad=0.4,
        fontsize=font_size,
    )

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, prune=None))
    if use_thousands_formatter:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(thousands_formatter))

    plt.tight_layout(rect=[0, 0, 1, 0.99], pad=0)
    save_figure(save_paths, y_label)


def load_sequences(seq_dirs, annotation_files=None):
    """Load timesync and annotation data for a list of sequence directories.

    Args:
        seq_dirs: list of directory paths, each containing timesync_info.csv
        annotation_files: optional explicit list of annotation file paths;
                          if None, looks for annotations.json in each seq_dir

    Returns:
        (timesync_contents, annotation_data) — two lists of equal length
    """
    from utils.common import read_timesync_file
    from utils.annotations import load_annotation_data

    if annotation_files is None:
        annotation_files = [os.path.join(d, 'annotations.json') for d in seq_dirs]
    timesync_contents = [read_timesync_file(os.path.join(d, 'timesync_info.csv')) for d in seq_dirs]
    annotation_data = [load_annotation_data(f) for f in annotation_files]
    return timesync_contents, annotation_data


def plot_stacked_histogram(
    plot_content,
    plot_names,
    bar_colors,
    save_paths,
    x_label,
    y_label,
    bins,
    avg_line_colors=None,
    figsize=(4, 4),
    y_max=None,
):
    """Stacked histogram of frame-level counts.

    Shared by labels_per_frame.py and box_rotations.py.

    Args:
        plot_content: list of lists of raw scalar values (one list per dataset)
        plot_names: dataset names
        bar_colors: fill colors (one per dataset)
        save_paths: output file paths
        x_label: x-axis label
        y_label: y-axis label
        bins: numpy array of equal-width bin edges
        avg_line_colors: if given, draws a dashed vertical line per dataset at its weighted avg
        y_max: override for y-axis upper limit
    """
    font_size = int(plt.rcParams.get('axes.labelsize', 16))
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bar_width = float(bins[1] - bins[0])

    all_counts, all_avgs = [], []
    for content in plot_content:
        counts, _ = np.histogram(content, bins=bins)
        all_counts.append(counts)
        all_avgs.append(weighted_avg(counts, bin_centers))

    if y_max is None:
        total = np.sum(all_counts, axis=0)
        y_max = int(total.max() + 0.25 * total.max())

    fig, ax = plt.subplots(figsize=figsize)

    all_bars = []
    for i, (counts, color, label) in enumerate(zip(all_counts, bar_colors, plot_names)):
        bars = ax.bar(
            bin_centers, counts, width=bar_width, label=label,
            color=color, edgecolor='black',
            bottom=sum(all_counts[:i]),
        )
        all_bars.append(bars)

    for bar_stack in zip(*all_bars):
        total_height = sum(bs.get_height() for bs in bar_stack)
        last_bar = bar_stack[-1]
        ax.text(
            last_bar.get_x() + last_bar.get_width() / 2,
            last_bar.get_y() + last_bar.get_height() + 100,
            f'{int(total_height)}', rotation=90,
            ha='center', va='bottom', color='black', fontsize=font_size,
        )

    ax.set_xlim([bins[0], bins[-1]])
    ax.set_ylim([0, y_max])

    if avg_line_colors is not None:
        for i, (avg, color) in enumerate(zip(all_avgs, avg_line_colors)):
            ax.axvline(avg, color=color, linestyle='--', linewidth=2)
            ax.text(
                avg + bins[-1] * 0.02,
                y_max * (0.85 + i * 0.12),
                f'{avg:.1f}', rotation=90, va='top',
                color=color, fontsize=font_size,
            )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(thousands_formatter))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5, integer=True, prune=None))

    step = max(1, len(bins) // 5)
    ax.set_xticks([bins[i] for i in range(0, len(bins), step)])
    ax.legend(loc='upper right')

    plt.tight_layout(rect=[0, 0, 1, 0.99], pad=0)
    save_figure(save_paths, y_label)
