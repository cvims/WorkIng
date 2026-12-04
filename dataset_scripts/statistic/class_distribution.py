# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import sys

# Get the parent directory of the current file
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import tqdm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from utils.annotations import convert_labels_from_tracks_wise_to_timestamp_wise

from statistic.figure_utils import DRIVING_COLOR_PALETTE_PRIMARY, OUT_DIR, OBJECT_CLASSES_ORDERED, create_empty_object_class_dict, object_class_name_converter, apply_latex_style, save_figure, fix_xticklabel_rotation, load_sequences

font_size = 18
apply_latex_style(font_size)


def prepare_class_distribution(timesync_content, annotation_data):
    object_class_counts = create_empty_object_class_dict(0)

    # annotation data to timestamp wise format
    ts_annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)

    # iterate timesync timestamps and check for corresponding annotation data
    timestamps_nanoseconds = timesync_content['timestamp_nanoseconds']
    for ts_nanoseconds in tqdm.tqdm(timestamps_nanoseconds, total=len(timestamps_nanoseconds), desc='Calculating the class distribution.'):
        if ts_nanoseconds in ts_annotation_data:
            for track in ts_annotation_data[ts_nanoseconds]:
                obj_k = object_class_name_converter(track['object_type'])
                object_class_counts[obj_k] += 1

    return object_class_counts


def plot_class_distribution(plot_content, plot_names, bar_colors, save_paths: list, figsize=(12, 4)):
    x = np.arange(len(OBJECT_CLASSES_ORDERED))  # group positions

    # Width of each bar within a group
    size_between_categories = 0.2
    n_bars = len(plot_content)
    bar_width = 1 / n_bars - (size_between_categories / n_bars)

    # Compute centered offsets
    if n_bars % 2 == 0:
        offsets = [(i - n_bars/2 + 0.5) * bar_width for i in range(n_bars)]
    else:
        offsets = [(i - n_bars//2) * bar_width for i in range(n_bars)]

    # Heights of bars
    bar_height_per_content = []
    for p_content in plot_content:
        bar_heights = [p_content.get(obj, 0) for obj in OBJECT_CLASSES_ORDERED]
        bar_height_per_content.append(bar_heights)

    # Plot
    _, ax = plt.subplots(figsize=figsize)
    ax.margins(x=0.01)

    ax.set_yscale('log')
    ax.tick_params(axis='y', which='minor', left=False, right=False)

    all_bars = []
    for offset, (bar_heights, color, label) in zip(offsets, zip(bar_height_per_content, bar_colors, plot_names)):
        bars = ax.bar(
            x + offset,
            bar_heights,
            width=bar_width,
            label=label,
            color=color,
            edgecolor='black',
            linewidth=0.3
        )
        all_bars.append(bars)


    # Add text inside bars
    def add_bar_labels(bars):
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height * 1.1,
                    f'${int(height)}$',
                    ha='center',
                    va='bottom',
                    fontsize=font_size,
                    rotation=90,
                    color='black' if height > 5 else 'black'
                )

    for bars in all_bars:
        add_bar_labels(bars)

    # Formatting
    ax.set_ylabel("Number of 3D box labels")  # Number of Objects")
    ax.set_xticks(x)
    ax.set_xticklabels([o for o in OBJECT_CLASSES_ORDERED], rotation=45, ha='right')
    
    fix_xticklabel_rotation(ax)

    # ax.set_title("Object Count per Intersection")
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, 1.03),
        ncol=3
    ) # , fontsize=8)

    # Flatten all bar heights into a single array
    all_heights = np.array(bar_height_per_content).flatten()

    # Avoid zeros for log scale (replace with 1 or a small positive value)
    ymax = all_heights.max()
    next_log = 10 ** (np.ceil(np.log10(ymax)) + 2)  # manual adjustment needed!

    ax.set_ylim([0, next_log])
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    loc = mticker.LogLocator()
    ax.yaxis.set_major_locator(loc)

    # remove last tick
    ticks = loc.tick_values(ax.get_ylim()[0], ax.get_ylim()[1])

    tick_labels = [r"$0$" if i == 0 else f"$10^{{{int(np.log10(t))}}}$" for i, t in enumerate(ax.get_yticks())]
    ax.set_yticklabels(tick_labels)
    ax.set_yticks(ticks[:-2])

    plt.tight_layout(rect=[0, 0, 1, 0.99], pad=0)  # leave 5% space at top

    save_figure(save_paths, 'Class distribution plot')


if __name__ == '__main__':
    path = "$HIGHWAY_RAW_ROOT/additional_tracks"
    
    outdir_file_path_pdf = os.path.join(OUT_DIR, 'class_distribution.pdf')
    outdir_file_path_svg = os.path.join(OUT_DIR, 'class_distribution.svg')
    
    bag_descriptions = [
        'construction_day',
        'construction_night',
    ]

    seq_dirs = [os.path.join(path, bd) for bd in bag_descriptions]
    timesync_contents, corresponding_annotation_data = load_sequences(seq_dirs)

    corresponding_names_for_plot = [
        'Day',
        'Dusk',
    ]

    bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY[n] for n in corresponding_names_for_plot]

    # PREPARE DATA FOR PLOT
    plot_content = [
        prepare_class_distribution(timesync_content, annotation_data) for timesync_content, annotation_data in zip(timesync_contents, corresponding_annotation_data)
    ]

    print('Sum of all labeled instances:', sum([b for a in plot_content for b in a.values()]))
    print("average number of labeled instances per timestamp:", [b for a in plot_content for b in a.values()]) / len(timesync_contents[0]['timestamp_nanoseconds'])
    # for a in plot_content:
    #     print(sum(list(a.values())))

    plot_class_distribution(
        plot_content,
        corresponding_names_for_plot,
        bar_colors,
        [outdir_file_path_pdf, outdir_file_path_svg],
        figsize=(16,4)
    )
