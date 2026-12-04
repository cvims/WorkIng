# Training and Evaluation Guide

This guide covers training and evaluating the perception, planning, and sim2real segmentation models included in this repo.

---

## Before You Start

### Data

Ensure the dataset preparation pipeline has been run first (see [DATASET.md](DATASET.md)).  
Both modules read data through symlinks under their respective `data/` folders — these are created automatically by the preparation scripts.

### Path variables

Several scripts contain a `BASE_SAVE_DIR` variable that controls where checkpoints and logs are written. Set it before running:

```bash
export BASE_SAVE_DIR=/your/output/path   # e.g. /data/WorkIng_experiments
```

Planning configs also contain a hardcoded `dataset_root` at the top of each config file — update this to match your planning dataset path before training or evaluating.

---

## Part 1 — WorkIng\_perception

Three detection models are supported, each with configs for the `carla`, `day`, and `night` splits.

| Model | Modality | Config dir |
|-------|----------|------------|
| CenterPoint | LiDAR-only | `WorkIng_perception/configs/CenterPoint/` |
| PETR | Camera-only | `WorkIng_perception/configs/PETR/` |
| BEVFusion | LiDAR + Camera | `WorkIng_perception/configs/BEVFusion/` |

All commands below are run from the `WorkIng_perception/` directory:

```bash
cd WorkIng_perception
```

### 1.1 Pretrained backbone (PETR only)

PETR requires a pretrained VoVNet image backbone. Place the checkpoint at:

```
WorkIng_perception/work_dirs/pretrained/imgbackbone_fcos3d_vovnet/fcos3d_vovnet_imgbackbone-remapped.pth
```

The `load_from` path in the PETR configs already points to this location.

### 1.2 Training

```bash
# Single-node multi-GPU training
bash tools/dist_train.sh <config> <num_gpus>
```

**Examples:**

```bash
# BEVFusion — CARLA split, 8 GPUs
bash tools/dist_train.sh configs/BEVFusion/carla/carla_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py 8

# CenterPoint — CARLA split, 4 GPUs
bash tools/dist_train.sh configs/CenterPoint/carla/carla_centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py 4

# PETR — CARLA split, 4 GPUs
bash tools/dist_train.sh configs/PETR/carla/carla_petr_vovnet_gridmask_p4_960x384-nus-working.py 4
```

Checkpoints and logs are written to `work_dirs/` relative to the config path.  
Multi-node training is supported via `NNODES`, `NODE_RANK`, and `MASTER_ADDR` environment variables.

### 1.3 Evaluation

```bash
# Single-node multi-GPU evaluation
bash tools/dist_test.sh <config> <checkpoint> <num_gpus>
```

**Examples:**

```bash
# BEVFusion — evaluate best checkpoint
bash tools/dist_test.sh \
    configs/BEVFusion/carla/carla_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py \
    work_dirs/camera_lidar_fusion/bevfusion/train_carla/best_NuScenes_metric_NDS_epoch_xx.pth \
    8

# CenterPoint
bash tools/dist_test.sh \
    configs/CenterPoint/carla/carla_centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py \
    work_dirs/lidar-only/centerpoint/train_carla/best_NuScenes_metric_NDS_epoch_xx.pth \
    4
```

### 1.4 Batch evaluation across models and splits

`tools/run_case_inference.sh` runs evaluation for all configured model–split pairs in one shot. Edit the `run_job` calls at the bottom of the script to point to your checkpoint directories and configs, then:

```bash
bash tools/run_case_inference.sh
```

Results are written to `work_dirs/case_analysis/<model>/<split>/`.

### 1.5 Config structure

Each model directory contains three config variants:

| Filename prefix | Purpose |
|----------------|---------|
| `carla_*` / `train_*` | Training config |
| `test_eval_*` | Evaluation config (stricter data filtering) |

Dataset-specific configs inherit from a shared `_base_` config inside each model folder.

---

## Part 2 — WorkIng\_planning

Two end-to-end planning models are supported.

| Model | Config dir | Train script | Eval script |
|-------|------------|--------------|-------------|
| VAD | `adzoo/vad/configs/VAD/` | `adzoo/vad/dist_train.sh` | `adzoo/vad/dist_test.sh` |
| UniAD | `adzoo/uniad/configs/stage2_e2e/` | `adzoo/uniad/uniad_dist_train.sh` | `adzoo/uniad/uniad_dist_eval.sh` |

All commands below are run from the `WorkIng_planning/` directory:

```bash
cd WorkIng_planning
```

### 2.1 Set data paths in configs

Each config file declares `dataset_root` near the top. Update it to your planning dataset path before running:

```python
# In adzoo/vad/configs/VAD/VAD_base_e2e_carla.py
# or   adzoo/uniad/configs/stage2_e2e/tiny_e2e_carla.py
dataset_root = "/your/path/to/planning_dataset/carla"
```

### 2.2 VAD

#### Available configs

| Config | Description |
|--------|-------------|
| `VAD_base_e2e_carla.py` | VAD-Base, CARLA data |
| `VAD_tiny_e2e_carla.py` | VAD-Tiny, CARLA data |
| `VAD_base_e2e_workIng.py` | VAD-Base, WorkIng-Highway data |
| `VAD_tiny_e2e_workIng.py` | VAD-Tiny, WorkIng-Highway data |

#### Pretrained checkpoint

VAD fine-tunes from a Bench2Drive pretrained checkpoint. Place it at:

```
WorkIng_planning/adzoo/vad/ckpts/vad_b2d_base.pth
```

The `RESUME_FROM` variable in `dist_train.sh` already points to this path.

#### Training

```bash
# VAD-Base, CARLA, 8 GPUs
bash adzoo/vad/dist_train.sh adzoo/vad/configs/VAD/VAD_base_e2e_carla.py 8

# VAD-Tiny, CARLA, 4 GPUs
bash adzoo/vad/dist_train.sh adzoo/vad/configs/VAD/VAD_tiny_e2e_carla.py 4
```

Edit `BASE_SAVE_DIR` in `dist_train.sh` to control the output directory.

#### Evaluation

```bash
bash adzoo/vad/dist_test.sh \
    adzoo/vad/configs/VAD/VAD_base_e2e_carla.py \
    /path/to/checkpoint.pth \
    8
```

### 2.3 UniAD

#### Available configs

| Config | Description |
|--------|-------------|
| `base_e2e_carla.py` | UniAD-Base, CARLA data |
| `tiny_e2e_carla.py` | UniAD-Tiny, CARLA data |
| `base_e2e_workIng.py` | UniAD-Base, WorkIng-Highway data |
| `tiny_e2e_workIng.py` | UniAD-Tiny, WorkIng-Highway data |

#### Training

```bash
# UniAD-Tiny, CARLA, 8 GPUs
bash adzoo/uniad/uniad_dist_train.sh adzoo/uniad/configs/stage2_e2e/tiny_e2e_carla.py 8
```

Edit `BASE_SAVE_DIR` in `uniad_dist_train.sh` to control the output directory.

#### Evaluation

```bash
bash adzoo/uniad/uniad_dist_eval.sh \
    adzoo/uniad/configs/stage2_e2e/tiny_e2e_carla.py \
    /path/to/checkpoint.pth \
    8
```

#### Visualization

```bash
bash adzoo/uniad/uniad_vis_result.sh \
    --predroot /path/to/prediction_result.pkl \
    --out_folder /path/to/output_folder \
    --demo_video output_video_name \
    --project_to_cam True
```

---

## Part 3 — Sim2Real 2D Instance Segmentation

Mask R-CNN and Mask DINO are trained on WorkIng-CARLA (COCO annotations from [DATASET.md, Section 3.3](DATASET.md#33-sim2real-2d-segmentation-dataset-optional)) and evaluated zero-shot on real ROADWork images. Both use their upstream code bases (`3rdparty/`). See [INSTALL.md, Section 8](INSTALL.md#8-sim2real-2d-segmentation-optional) for setup.

Because the WorkIng-CARLA annotations use ROADWork's category ids, the ROADWork annotation files can be used for evaluation unchanged.

| Data | Annotation file |
|------|-----------------|
| Train (synthetic) | `instances_workingcarla_train.json` (from `carla_to_coco.py --categories roadwork`) |
| Test (real) | `$ROADWORK_ROOT/annotations/<TODO: ROADWork test split json>` |

### 3.1 Mask R-CNN (mmdetection)

```bash
cd 3rdparty/mmdetection2d
# Evaluate a released checkpoint
python tools/test.py <config> <checkpoint.pth>
# Train
bash tools/dist_train.sh <config> <num_gpus>
```

### 3.2 Mask DINO (detectron2)

```bash
cd 3rdparty/MaskDINO
# Evaluate a released checkpoint
python train_net.py --eval-only --num-gpus <num_gpus>     --config-file <config> MODEL.WEIGHTS <checkpoint.pth>
# Train
python train_net.py --num-gpus <num_gpus> --config-file <config>
```

Pretrained checkpoints: [Hugging Face](https://huggingface.co/XujunXie-dev/WorkIng-Dataset).

---

## Output Structure

### WorkIng\_perception

```
WorkIng_perception/work_dirs/
├── lidar-only/centerpoint/<split>/
├── camera-only/petr/<split>/
├── camera_lidar_fusion/bevfusion/<split>/
│   ├── best_NuScenes_metric_NDS_epoch_XX.pth
│   ├── epoch_XX.pth
│   └── YYYYMMDD_HHMMSS.log
└── case_analysis/<model>/<split>/
    └── results_nusc.json
```

### WorkIng\_planning

```
$BASE_SAVE_DIR/
└── adzoo/vad/configs/VAD/<config_name>/
    ├── epoch_XX.pth
    ├── latest.pth
    └── logs/
        └── train.log
```
