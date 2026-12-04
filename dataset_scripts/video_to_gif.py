# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
Convert a video clip to an optimised GIF using ffmpeg's two-pass palette method.

Usage examples:
    # Full video, default settings (640 wide, 10 fps)
    python dataset_scripts/video_to_gif.py input.mp4 output.gif

    # Trim to first 10 seconds, 480 wide, 15 fps
    python dataset_scripts/video_to_gif.py input.mp4 output.gif --start 0 --duration 10 --width 480 --fps 15

    # No resizing, keep original size
    python dataset_scripts/video_to_gif.py input.mp4 output.gif --width -1
"""

import argparse
import os
import subprocess
import sys
import tempfile
from typing import Optional


def run(cmd: list, label: str) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] {label} failed:")
        print(result.stderr)
        sys.exit(1)


def video_to_gif(
    input_path: str,
    output_path: str,
    start: Optional[float],
    duration: Optional[float],
    width: int,
    fps: int,
    loop: int,
) -> None:
    if not os.path.isfile(input_path):
        print(f"[ERROR] Input file not found: {input_path}")
        sys.exit(1)

    scale = f"scale={width}:-1:flags=lanczos" if width > 0 else "scale=iw:ih:flags=lanczos"
    vf_palette = f"fps={fps},{scale},palettegen=stats_mode=diff"
    vf_gif    = f"fps={fps},{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"

    # Build common time args
    time_args: list[str] = []
    if start is not None:
        time_args += ["-ss", str(start)]
    if duration is not None:
        time_args += ["-t", str(duration)]

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        palette_path = tmp.name

    try:
        # Pass 1: generate palette
        print("[1/2] Generating palette…")
        run(
            ["ffmpeg", "-y"] + time_args + ["-i", input_path, "-vf", vf_palette, palette_path],
            "palette generation",
        )

        # Pass 2: render GIF
        print("[2/2] Rendering GIF…")
        run(
            ["ffmpeg", "-y"] + time_args + [
                "-i", input_path,
                "-i", palette_path,
                "-filter_complex", vf_gif,
                "-loop", str(loop),
                output_path,
            ],
            "GIF rendering",
        )

        size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"[OK] Saved to: {output_path}  ({size_mb:.1f} MB)")

    finally:
        os.unlink(palette_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a video (or clip) to an optimised GIF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input",  help="Input video file")
    parser.add_argument("output", help="Output GIF path")
    parser.add_argument("--start",    type=float, default=None, help="Start time in seconds")
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds")
    parser.add_argument("--width",  type=int, default=640,
                        help="Output width in pixels; use -1 to keep original size")
    parser.add_argument("--fps",    type=int, default=10,  help="Output frame rate")
    parser.add_argument("--loop",   type=int, default=0,
                        help="GIF loop count (0 = infinite, 1 = play once, etc.)")
    args = parser.parse_args()

    video_to_gif(
        input_path=args.input,
        output_path=args.output,
        start=args.start,
        duration=args.duration,
        width=args.width,
        fps=args.fps,
        loop=args.loop,
    )


if __name__ == "__main__":
    main()
