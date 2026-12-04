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

from utils.common import load_calibration_file
from utils.annotations import convert_labels_from_tracks_wise_to_timestamp_wise

from statistic.figure_utils import DRIVING_COLOR_PALETTE_PRIMARY, DRIVING_COLOR_PALETTE_SECONDARY, OUT_DIR, thousands_formatter, apply_latex_style, save_figure, load_sequences

font_size = 16
apply_latex_style(font_size)


def prepare_object_positions(timesync_content, annotation_data, vTl):
    object_positions = {}

    # annotation data to timestamp wise format
    ts_annotation_data = convert_labels_from_tracks_wise_to_timestamp_wise(annotation_data)

    # iterate timesync timestamps and check for corresponding annotation data
    timestamps_nanoseconds = timesync_content['timestamp_nanoseconds']
    for ts_nanoseconds in tqdm.tqdm(timestamps_nanoseconds, total=len(timestamps_nanoseconds), desc='Preparing data for range box distribution plot.'):
        if ts_nanoseconds in ts_annotation_data:
            for track in ts_annotation_data[ts_nanoseconds]:
                if track['object_type'] in object_positions:
                    object_positions[track['object_type']].append(vTl @ np.array([*track['position'], 1]))  # x,y,z
                else:
                    object_positions[track['object_type']] = [vTl @ np.array([*track['position'], 1])]  # x,y,z

    return object_positions


def plot_range_box_distribution(plot_content, plot_names, bar_colors, font_colors, save_paths: list, object_class, figsize=(4, 4), absolute_max_range=200):
    """
    Plot stacked line chart of annotation counts based on distance.


    Args:
    plot_content: list of lists of object positions (x,y,z).
    plot_names: names for each sequence (legend labels).
    bar_colors: colors for each sequence.
    font_colors: colors for each bin segment and plot content.
    save_paths: list of file paths where the plot should be saved.
    figsize: tuple for figure size.
    """
    # Convert positions -> distances (Euclidean norm)
    all_distances = []
    for positions in plot_content:
        distances = [np.linalg.norm(p) for p in positions]
        all_distances.append(distances)

    # Define bins in steps of 10 meters
    max_distance = max(max(d) for d in all_distances if len(d) > 0)
    max_distance = max_distance if max_distance <= absolute_max_range else absolute_max_range
    bin_size = 10
    bins = np.arange(0, max_distance, bin_size)
    bins = np.append(bins, [max_distance, 99999999])

    # Count annotations per bin
    histograms = []
    for distances in all_distances:
        counts, _ = np.histogram(distances, bins=bins)
        histograms.append(counts)

    # Midpoints of bins for plotting
    # bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_edges_left = bins[:-1]

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    cumulative = np.zeros_like(histograms[0])
    for counts, name, color in zip(histograms, plot_names, bar_colors):
        new_cumulative = cumulative + counts

        # plot line at the *top* of this stack
        ax.plot(bin_edges_left, new_cumulative, label=name, color=color)

        # fill area between previous and new cumulative
        ax.fill_between(bin_edges_left, cumulative, new_cumulative, alpha=1, color=color)

        cumulative = new_cumulative  # update for next stack

    y_max = np.sum(np.array(histograms), axis=0)
    y_max = int(y_max.max() + 0.1 * y_max.max())

    # Plot settings
    ax.set_xlim([0, max_distance])
    ax.set_ylim([0, y_max])

    ticks = np.arange(0, max_distance + 1, 50)
    labels = [f'$\\mathdefault{t}$' for t in ticks]          # all labels in LaTeX math mode
    labels[-1] = fr"$\geq {ticks[-1]}$"          # last label in LaTeX with ≥

    # Reporting bins (same as your desired ranges)
    report_bins = ticks
    bin_labels = [f'$\\mathdefault{ticks[i-1]}$'+'-'+f'$\\mathdefault{ticks[i]}$:' for i in range(1, len(ticks[1:])+1)]
    bin_labels[-1] = f'$\geq {ticks[-2]}$'

    # Compute counts for each sequence in these bins
    all_report_counts = []
    for distances in all_distances:
        counts, _ = np.histogram(distances, bins=list(report_bins) + [np.inf])
        all_report_counts.append(counts)

    # X positions = center of each bin
    report_centers = (report_bins[:-1] + report_bins[1:]) / 2   # e.g., 25, 75, 125,...
    
    base_y = y_max * 0.03  # start of stacked counts
    line_height = y_max * 0.065  # vertical step per sequence
    label_offset = y_max * 0.02  # extra space above last stacked count for bin label

    for bin_index, x in enumerate(report_centers):
        # Stack counts per sequence inside the bin
        for seq_index, (name, color) in enumerate(zip(plot_names, font_colors)):
            y = base_y + seq_index * line_height
            count = all_report_counts[seq_index][bin_index]
            ax.text(
                x, y,
                f"{count}",
                ha="center",
                va="bottom",
                color=color,
                fontsize=font_size
            )
        # Add bin label just above stacked counts
        y_bin_label = base_y + len(plot_names) * line_height + label_offset
        ax.text(
            x, y_bin_label,
            bin_labels[bin_index],
            ha="center",
            va="bottom",
            color="black",
            fontsize=font_size
        )

    plt.xlabel("Distance in meters")
    plt.ylabel("Number of 3D box labels")
    plt.title(object_class + " range distribution")
    plt.xticks(ticks, labels)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    ax.yaxis.set_major_formatter(mticker.FuncFormatter(thousands_formatter))
    plt.tight_layout(rect=[0, 0, 1, 0.99], pad=0)

    save_figure(save_paths, 'Range box distributions plot')


if __name__ == '__main__':
    root_dir = '$HIGHWAY_RAW_ROOT/rosbags_converted'

    calibration_file_path = os.path.join(root_dir, "ci_day_1706", "calibration.json")
    calibration_data = load_calibration_file(calibration_file_path)
    vTl = calibration_data['lidars']['middle_lidar']['vTl']

    seq_dirs = [
        os.path.join(root_dir, "ci_day_1706"),
        os.path.join(root_dir, "ci_night_2506"),
    ]

    timesync_contents, corresponding_annotation_data = load_sequences(seq_dirs)

    corresponding_names_for_plot = [
        'Day',
        'Night'
    ]

    bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY[n] for n in corresponding_names_for_plot]

    # PREPARE DATA FOR PLOT
    plot_content = [
        prepare_object_positions(timesync_content, annotation_data, vTl) for timesync_content, annotation_data in zip(timesync_contents, corresponding_annotation_data)
    ]

    font_colors = [DRIVING_COLOR_PALETTE_SECONDARY[n] for n in corresponding_names_for_plot]
    total = [[], []]
    
    for name in ['Van', 'Car', 'Bus', 'Cyclist', 'Truck', 'Trailer', 'Other', 'Pedestrian', 'Motorcycle']:
        object_content = [plot_content[0][name]]
        total[0].extend(plot_content[0][name])
        corresponding_names_for_plot = [f'Day-{name}']
        bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY["Day"]]
        font_colors = [DRIVING_COLOR_PALETTE_SECONDARY["Day"]]
        fig_name = "Barrier" if name == "Other" else name
        if name in plot_content[1]:
            total[1].extend(plot_content[1][name])
            object_content = [plot_content[0][name], plot_content[1][name]]
            corresponding_names_for_plot = [f'Day-{fig_name}', f'Night-{fig_name}']
            bar_colors = [DRIVING_COLOR_PALETTE_PRIMARY["Day"], DRIVING_COLOR_PALETTE_PRIMARY["Night"]]
            font_colors = [DRIVING_COLOR_PALETTE_SECONDARY["Day"], DRIVING_COLOR_PALETTE_SECONDARY["Night"]]
            
        outdir_file_path_pdf = os.path.join(OUT_DIR, f'range_box_distributions_{fig_name}.pdf')
        outdir_file_path_svg = os.path.join(OUT_DIR, f'range_box_distributions_{fig_name}.svg')
        
        plot_range_box_distribution(
            object_content,
            corresponding_names_for_plot,
            bar_colors,
            font_colors,
            [outdir_file_path_pdf, outdir_file_path_svg],
            object_class=fig_name
        )
        
    outdir_file_path_pdf = os.path.join(OUT_DIR, f'range_box_distributions_Total.pdf')
    outdir_file_path_svg = os.path.join(OUT_DIR, f'range_box_distributions_Total.svg')
    
    plot_range_box_distribution(
            total,
            ['Day', 'Night'],
            [DRIVING_COLOR_PALETTE_PRIMARY["Day"], DRIVING_COLOR_PALETTE_PRIMARY["Night"]],
            [DRIVING_COLOR_PALETTE_SECONDARY["Day"], DRIVING_COLOR_PALETTE_SECONDARY["Night"]],
            [outdir_file_path_pdf, outdir_file_path_svg],
            object_class="Total"
        )
    
