# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import os
import json
import logging
import argparse
from functools import partial
from pqdm.processes import pqdm

from carla_utils import (
    load_data_dirs, check_route, generate_train_val_split,
    process_scene, ExtractCustomNuscenes,
)


def run_split_generation(args):
    data_dir    = f"{args.dataset_root}/data"
    result_dir  = f"{args.dataset_root}/results/expert_traj"
    save_path   = f"{args.dataset_root}/splits/{args.split_name}"

    print("=== Stage 1: Generating train/val split ===")
    data_dirs = load_data_dirs(data_dir)
    data_dirs = check_route(result_dir, data_dirs)
    generate_train_val_split(data_dirs, save_path, args.val_map)
    print(f"Split saved to: {save_path}")


def run_carla_conversion(args):
    work_dir   = f"{args.dataset_root}/data"
    save_path  = f"{args.dataset_root}/converted"
    split_path = f"{args.dataset_root}/splits/{args.split_name}"
    os.makedirs(save_path, exist_ok=True)

    with open(split_path, 'r') as f:
        split_data = json.load(f)

    all_paths = split_data["train"] + split_data["val"]
    scenes = [p.split('/')[-2:] for p in all_paths]

    print(f"=== Stage 2: Converting {len(scenes)} scenes ({args.num_workers} workers) ===")
    process_fn = partial(process_scene, base_work_dir=work_dir, base_save_path=save_path,
                         downsample_step=args.downsample_step)
    results = pqdm(scenes, process_fn, n_jobs=args.num_workers)

    success = sum(1 for r in results if isinstance(r, str) and r.startswith("[SUCCESS]"))
    errors  = [r for r in results if not (isinstance(r, str) and r.startswith("[SUCCESS]"))]
    for e in errors:
        print(e)
    print(f"Conversion complete: {success}/{len(scenes)} succeeded, {len(errors)} failed.")


def run_nuscenes_conversion(args):
    root_folder    = f"{args.dataset_root}/converted"
    target_folder  = f"{args.dataset_root}/carla"
    split_path     = f"{args.dataset_root}/splits/{args.split_name}"
    os.makedirs(target_folder, exist_ok=True)

    with open(split_path, 'r') as f:
        split_dict = json.load(f)

    train_sequences = [p.split('/')[-1] for p in split_dict["train"]]
    val_sequences   = [p.split('/')[-1] for p in split_dict["val"]]
    sequences       = train_sequences + val_sequences

    print(f"=== Stage 3: Creating NuScenes format ({len(sequences)} sequences) ===")
    for version in ('v1.0-trainval', 'v1.0-test'):
        print(f"  Processing version: {version}")
        obj = ExtractCustomNuscenes(
            root_folder, sequences, target_folder,
            version=version,
            train_seq_names=train_sequences,
            use_multiprocessing=True,
            num_workers=args.num_workers,
        )
        obj.write_tables()
        obj.write_split()
    print(f"NuScenes tables written to: {target_folder}")


def main():
    parser = argparse.ArgumentParser(description='CARLA → WorkIng perception dataset pipeline')
    parser.add_argument('--dataset_root', type=str, required=True,
                        help='Root directory of the CARLA dataset')
    parser.add_argument('--split_name',   type=str, default='v1_train_val.json',
                        help='Filename for the train/val split JSON')
    parser.add_argument('--val_map',   type=str, default='Town13',
                        help='Map name assigned to validation')
    parser.add_argument('--num_workers',  type=int, default=128,
                        help='Number of parallel workers for conversion stages')
    parser.add_argument('--downsample_step', type=int, default=1,
                        help='Frame downsampling step for Stage 2 (1=no downsampling, 2=keep every 2nd frame)')
    parser.add_argument('--skip_split',    action='store_true',
                        help='Skip Stage 1 (train/val split generation)')
    parser.add_argument('--skip_convert',  action='store_true',
                        help='Skip Stage 2 (CARLA → intermediate format)')
    parser.add_argument('--skip_nuscenes', action='store_true',
                        help='Skip Stage 3 (intermediate → NuScenes format)')
    args = parser.parse_args()

    logging.basicConfig(
        filename='pipeline.log', level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )

    if not args.skip_split:
        run_split_generation(args)
    if not args.skip_convert:
        run_carla_conversion(args)
    if not args.skip_nuscenes:
        run_nuscenes_conversion(args)


if __name__ == '__main__':
    main()
