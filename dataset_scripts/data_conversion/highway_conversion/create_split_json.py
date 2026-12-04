# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
Generate a planning split JSON from an existing split directory layout.

Input layout (created by create_sequences_from_annotation_file.py):
    <data-path>/train/<seq_id>/
    <data-path>/val/<seq_id>/
    <data-path>/test/<seq_id>/       (optional)

Output JSON:
    {"train": ["000", "001", ...], "val": ["050", ...]}
"""
import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Create a planning split JSON from a split directory layout."
    )
    parser.add_argument(
        "--data-path", required=True,
        help="Root path containing train/val/test subdirectories "
             "(e.g. /data/splits/night).",
    )
    parser.add_argument(
        "--out", required=True,
        help="Output JSON file path (e.g. /data/splits/night_split.json).",
    )
    args = parser.parse_args()

    splits = {}
    for sp in ("train", "val", "test"):
        d = os.path.join(args.data_path, sp)
        if not os.path.isdir(d):
            continue
        seqs = sorted(
            f for f in os.listdir(d)
            if os.path.isdir(os.path.join(d, f))
        )
        if seqs:
            splits[sp] = seqs

    if not splits:
        print(
            f"[ERROR] No train/val/test directories found under {args.data_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(splits, f, indent=2)

    total = sum(len(v) for v in splits.values())
    print(
        f"Wrote {args.out}: {total} sequences — "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
    )


if __name__ == "__main__":
    main()
