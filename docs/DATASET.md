# Dataset Creation Guide

This guide covers how to download the two datasets, how to collect additional WorkIng-CARLA data, and how to convert the data into the `.pkl` index files consumed by the perception and planning models.

## Overview

| Dataset | Source | Download |
|---------|--------|----------|
| WorkIng-Highway | Real-vehicle recordings (128-ch LiDAR, 6 cameras, RTK-GPS) | [Harvard Dataverse](https://doi.org/10.7910/DVN/PD1SGT) |
| WorkIng-CARLA | CARLA 0.9.15 simulator (expert autopilot) | [Harvard Dataverse](https://doi.org/10.7910/DVN/PD1SGT) |

After downloading, point the environment variables used throughout this guide to the extracted folders:

```bash
export HIGHWAY_DATASET_ROOT=/your/path/to/WorkIng-Highway
export CARLA_DATASET_ROOT=/your/path/to/WorkIng-CARLA
export PLANNING_DATASET_ROOT=/your/path/to/planning_dataset   # output folder for planning pkl files
```

Both datasets are ultimately converted to the same two internal formats:
- **Perception pkl** — NuScenes-style index consumed by `WorkIng_perception`
- **Planning pkl** — VAD/UniAD-style index consumed by `WorkIng_planning`

See [`dataset_scripts/docs/`](../dataset_scripts/docs/) for field-level pkl format specs.

---

## 1. WorkIng-Highway

Real-vehicle highway recordings with six work-zone topologies, split into `day` and `night` sequences. The preparation scripts expect the converted recordings at:

```
$HIGHWAY_DATASET_ROOT/
└── rosbags_converted/
```

No collection step is needed. Continue with [Section 3](#3-dataset-preparation) using `SEQ_NAME=day` or `SEQ_NAME=night`. The conversion scripts are in `dataset_scripts/data_conversion/highway_conversion/`.

---

## 2. WorkIng-CARLA Data Collection (optional)

The released WorkIng-CARLA dataset can be used directly. Follow this section only if you want to record additional routes or scenarios.

The CARLA dataset is collected by running a rule-based expert autopilot across WorkIng work-zone scenarios.

### 2.1 Environment setup

```bash
cd WorkIng_CARLA
source setup.bash      # sets CARLA_ROOT, SCENARIO_RUNNER_ROOT, LEADERBOARD_ROOT, PYTHONPATH
```

`setup.bash` expects CARLA 0.9.15 to be installed. Adjust `CARLA_ROOT` inside the script to your install path.

### 2.2 Prepare route files

The routes are stored under `leaderboard_autopilot/data/WorkIng-CARLA/failed_routes/`. Before launching collection, split the route XML into per-GPU chunks:

```bash
python tools/split_xml.py \
    leaderboard_autopilot/data/WorkIng-CARLA/failed_routes \
    <num_tasks> expert traj
```

This is done automatically by `run_multi_leaderboard.sh` on the first run (guarded by a `.flag` file).

### 2.3 Launch data collection (multi-GPU)

Edit the top of `run_multi_leaderboard.sh` to set:

| Variable | Description |
|----------|-------------|
| `GPU_RANK_LIST` | GPU indices to use, e.g. `(0 1 2 3)` |
| `TASKS_PER_GPU` | Parallel CARLA instances per GPU (1–2) |
| `SAVE_DIR` | Root output path for collected data (set to your own storage location) |

Then run:

```bash
bash run_multi_leaderboard.sh
```

Each task writes data to `$SAVE_DIR/data/failed_routes/` and route result JSON to `$SAVE_DIR/results/expert_traj/`.

### 2.4 Collected data layout

```
$SAVE_DIR/
├── data/
│   └── failed_routes/
│       └── Town01_route1/
│           └── scenario_0/
│               ├── rgb_front/          # .jpg images
│               ├── rgb_front_left/
│               ├── rgb_front_right/
│               ├── rgb_back/
│               ├── rgb_back_left/
│               ├── rgb_back_right/
│               ├── lidar/              # .pcd.bin point clouds
│               └── anno/               # per-frame annotation .json.gz
└── results/
    └── expert_traj/                    # per-route success/failure JSON
```

### 2.5 Work-zone scenario categories

| Category | Base scenario | Follow scenario |
|----------|--------------|-----------------|
| `SingleLaneClosure` | `BasicRoadwork` | `FollowLeadingVehicle_BasicRoadwork` |
| `LateralLaneShift` | `BoundaryWorkzone` | `FollowLeadingVehicle_BoundaryWorkzone` |
| `HalfRoadClosure` | `Bidirectional4LaneWorkzone` | `FollowLeadingVehicle_Bidirectional4LaneWorkzone` |
| `DoubleLaneClosure` | `DoubleLaneClosure` | `FollowLeadingVehicle_DoubleLaneClosure` |
| `ShoulderWorkZone` | `ThreeLaneShift` | `FollowingLeadingVehicle_ThreeLaneShift` |
| `InteriorWorkZone` | `InteriorLaneClosure` | `FollowLeadingVehicle_InteriorLaneClosure` |

---

## 3. Dataset Preparation

All preparation scripts are in `dataset_scripts/` and can be run from any directory. They read their paths from environment variables and stop with an error message if a required one is not set:

| Variable | Needed for |
|----------|------------|
| `CARLA_DATASET_ROOT` | `SEQ_NAME=carla` |
| `HIGHWAY_DATASET_ROOT` | `SEQ_NAME=day` / `night` |
| `PLANNING_DATASET_ROOT` | planning pkl output (Section 3.2) |
| `ROADWORK_ROOT` | ROADWork annotations, sim2real segmentation only (Section 3.3) |

### 3.1 Perception dataset

**Script:** `dataset_scripts/create_working_perception_dataset.sh`

Select the pipeline with `SEQ_NAME` (default `carla`):
- `carla` — WorkIng-CARLA pipeline
- `day` / `night` — WorkIng-Highway pipeline

#### CARLA pipeline

```bash
SEQ_NAME=carla bash dataset_scripts/create_working_perception_dataset.sh
```

Internally runs three stages:

| Stage | Script | Output |
|-------|--------|--------|
| 1 — split | `generate_working-perception_pkl.py` (stage 1) | `$CARLA_DATASET_ROOT/splits/v1_train_val.json` |
| 2 — CARLA → intermediate | `generate_working-perception_pkl.py` (stage 2) | `$CARLA_DATASET_ROOT/converted/` |
| 3 — NuScenes tables | `generate_working-perception_pkl.py` (stage 3) | `$CARLA_DATASET_ROOT/carla/` (NuScenes format) |

Then runs `WorkIng_perception/tools/create_data.py` to produce the final pkl:

```
data/nuscenes-working/carla/
├── working-perception_infos_train.pkl
└── working-perception_infos_val.pkl
```

A symlink `data/nuscenes-working/carla → $CARLA_DATASET_ROOT/carla` is created automatically.

Key parameters (edit in script):

| Variable | Default | Description |
|----------|---------|-------------|
| `VAL_MAP` | `Town13` | Town held out for validation |
| `NUM_WORKERS` | `128` | Parallel workers for conversion |
| `DOWNSAMPLE_STEP` | `1` | Frame downsampling (1 = no downsampling) |

#### Highway pipeline

```bash
SEQ_NAME=day   bash dataset_scripts/create_working_perception_dataset.sh
SEQ_NAME=night bash dataset_scripts/create_working_perception_dataset.sh
```

The highway branch runs:
1. `create_sequences_from_annotation_file.py` — splits rosbag recordings into train/val/test sequences
2. `create_nuscenes_format.py` — converts to NuScenes JSON tables
3. `WorkIng_perception/tools/create_data.py` — produces perception pkl

### 3.2 Planning dataset

**Script:** `dataset_scripts/create_working_planning_dataset.sh`

```bash
# CARLA planning pkl
SEQ_NAME=carla bash dataset_scripts/create_working_planning_dataset.sh

# Highway planning pkl
SEQ_NAME=day   bash dataset_scripts/create_working_planning_dataset.sh
SEQ_NAME=night bash dataset_scripts/create_working_planning_dataset.sh
```

#### CARLA pipeline

Reads the same raw CARLA data and produces:

```
$PLANNING_DATASET_ROOT/carla/
├── data/         →  symlink to $CARLA_DATASET_ROOT/data
└── info/
    ├── working-planing_infos_train.pkl
    └── working-planing_infos_val.pkl
```

Key parameters (edit in script):

| Variable | Default | Description |
|----------|---------|-------------|
| `NUM_WORKERS` | `128` | Parallel workers |
| `LOG_DIR` | `<repo>/tmp` | Log directory (environment variable) |

#### Highway pipeline

Runs:
1. `create_sequences_from_annotation_file.py` (if split dirs don't exist)
2. `create_split_json.py` — generates `{seq_name}_split.json`
3. `create_working-planning_realvehicle.py` — produces planning pkl

> **Note (highway only):** `utils/common.py` imports `rospy` at module level. Source a ROS environment before running:
> ```bash
> source /opt/ros/<distro>/setup.bash
> ```

### 3.3 Sim2Real 2D segmentation dataset (optional)

For the Mask R-CNN / Mask DINO sim2real experiment, WorkIng-CARLA scenes are converted to COCO instance annotations that use the ROADWork category ids:

```bash
cd dataset_scripts/data_conversion/segmentation
python carla_to_coco.py $CARLA_DATASET_ROOT/data/<route>/<scenario> ...     --categories roadwork --out instances_workingcarla_train.json --workers 16
```

Download the real-image evaluation set from the [ROADWork dataset](https://github.com/anuragxel/roadwork-dataset) and set `ROADWORK_ROOT` to it. See [`dataset_scripts/data_conversion/segmentation/README.md`](../dataset_scripts/data_conversion/segmentation/README.md) for details and QA tools.

---

## 4. Supplemental Tools

### Image anonymization (`dataset_scripts/image_anonymization.py`)

Applies Gaussian blur to bounding-box regions from an anonymization JSON file. Currently configured for a specific data folder — edit the `data_folder`, `anonymization_folder`, and `out_folder` variables at the bottom of the script, then run:

```bash
python dataset_scripts/image_anonymization.py
```

### Video visualization (`dataset_scripts/create_video.py`)

Creates LiDAR–camera composite videos from converted rosbag sequences:

```bash
python dataset_scripts/create_video.py \
    --data-path /path/to/rosbags_converted \
    --sequence-name <seq_name> \
    --video-output-dir ./output_videos \
    --video-filename <output_name>
```

### CARLA video visualization (`dataset_scripts/create_carla_video.py`)

Creates visualization videos from CARLA collected data, overlaying camera images with bounding-box annotations filtered by weather and scenario category. Edit `ROUTE_XML_DIR` and `RESULTS_DIR` at the top of the script to point to your data, then run:

```bash
python dataset_scripts/create_carla_video.py
```
