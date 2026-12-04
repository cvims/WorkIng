# WorkIng: A Real-World and Synthetic Highway Work-Zone Benchmark Dataset for Autonomous Navigation

<p align="center">
  <a href="https://arxiv.org/abs/2610.41772" target="_blank">
    <img src="https://img.shields.io/badge/arXiv-2610.41772-red?logo=arxiv" alt="arXiv"></a>
  <a href="https://github.com/cvims/WorkIng" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-Code-black?logo=github" alt="Code"></a>
  <a href="https://doi.org/10.7910/DVN/PD1SGT" target="_blank">
    <img src="https://img.shields.io/badge/Dataset-Harvard%20Dataverse-blue" alt="Dataset"></a>
  <a href="https://huggingface.co/XujunXie-dev/WorkIng-Dataset" target="_blank">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow" alt="Checkpoints"></a>
</p>

- **Code:** <https://github.com/cvims/WorkIng>
- **Paper:** [arXiv:2610.41772](https://arxiv.org/abs/2610.41772)
- **Dataset:** [Harvard Dataverse, doi:10.7910/DVN/PD1SGT](https://doi.org/10.7910/DVN/PD1SGT) (CC0 1.0)
- **Model checkpoints:** [Hugging Face, XujunXie-dev/WorkIng-Dataset](https://huggingface.co/XujunXie-dev/WorkIng-Dataset)


<p align="center">
  <img src="docs/imgs/title_image.png" alt="WorkIng overview" width="100%">
</p>

## Abstract

Highway work zones are critical edge cases for autonomous vehicles (AVs), combining atypical geometries and jurisdiction-specific regulations that existing benchmarks fail to capture: real-world datasets lack $360^\circ$ multi-modal, full-scene 3D work zone annotation, and no single recorded site can span the layouts and regulatory variants needed for generalizable models. We present **WorkIng**, a dual-domain benchmark and training resource. **WorkIng-Highway** provides a $360^\circ$ multi-modal work zone benchmark with synchronized 128-channel LiDAR, six RGB cameras, and RTK-GPS across 32\,km, yielding 12,000+ annotated frames and 227,399 tracked 3D bounding boxes. **WorkIng-CARLA** complements this with procedural simulation spanning 24 regulation-aware scenarios across six canonical topologies and six international traffic standards, populated by 100+ custom 3D assets. Benchmarking representative 3D detection and end-to-end planning architectures shows that real-world data remains the primary performance driver, and that scenario-stratified synthetic augmentation improves architectures across 2D recognition, 3D detection, and trajectory planning. 

---

## WorkIng-CARLA Demo

<p align="center">
  <img src="docs/imgs/carla_topdown_route.gif" alt="WorkIng-CARLA scenario grid — six work-zone topologies" width="960">
</p>

---

## Repository Structure

```
WorkIng/
├── WorkIng_CARLA/          # CARLA simulation environment and data collection
├── WorkIng_perception/     # 3D detection models (CenterPoint, PETR, BEVFusion)
├── WorkIng_planning/       # E2E planning models (VAD, UniAD)
├── dataset_scripts/        # Dataset conversion, preparation and statistics scripts
├── 3rdparty/               # Submodules: mmdetection, MaskDINO, ROADWork (sim2real 2D segmentation)
└── docs/                   # Documentation and supplemental material
```

The preparation scripts create `data/` symlinks that point to your processed datasets (see [docs/DATASET.md](docs/DATASET.md)).

---

## Documentation

| Guide | Description |
|-------|-------------|
| [Installation](docs/INSTALL.md) | Environment setup, PyTorch, MMCV, and submodule compilation |
| [Dataset](docs/DATASET.md) | Download, CARLA data collection, and dataset preparation pipelines |
| [Training & Evaluation](docs/TRAIN_EVAL.md) | Train and evaluate perception, planning, and sim2real segmentation models |

---

## Datasets

Both datasets are publicly available on Harvard Dataverse ([doi:10.7910/DVN/PD1SGT](https://doi.org/10.7910/DVN/PD1SGT), CC0 1.0); pretrained checkpoints are on Hugging Face:

| Dataset | Content | Download |
|---------|---------|----------|
| WorkIng-Highway | Real-vehicle recordings: LiDAR, 6 cameras, RTK-GPS, 3D boxes | [Harvard Dataverse](https://doi.org/10.7910/DVN/PD1SGT) |
| WorkIng-CARLA | Simulated work-zone routes, perception and planning annotations | [Harvard Dataverse](https://doi.org/10.7910/DVN/PD1SGT) |
| Pretrained checkpoints | Detection, planning and 2D segmentation models from the paper | [Hugging Face](https://huggingface.co/XujunXie-dev/WorkIng-Dataset) |

See [docs/DATASET.md](docs/DATASET.md) for the folder layout and how to build the training index files.

### WorkIng-Highway

Real-vehicle recordings on German highways featuring six canonical work-zone topologies. Sensors: 128-channel LiDAR, six RGB cameras, RTK-GPS.

- 32.0 km of annotated highway driving
- 12,000+ key frames with 3D bounding boxes
- 227,399 annotated 3D bounding boxes
- Six work-zone layout categories

### WorkIng-CARLA

Procedurally generated work-zone scenarios in CARLA 0.9.15.

- 24 regulation-aware scenario templates
- Six canonical work-zone topologies
- Six international traffic standards (DE, US, UK, FR, NL, AT)
- 100+ custom 3D assets (signs, barriers, road works equipment)
- Expert autopilot data collection across multiple CARLA towns

---

## Models

### 3D Object Detection (`WorkIng_perception`)

| Model | Modality | Reference |
|-------|----------|-----------|
| CenterPoint | LiDAR-only | [CenterPoint](https://arxiv.org/abs/2006.11275) |
| PETR | Camera-only | [PETR](https://arxiv.org/abs/2203.05625) |
| BEVFusion | LiDAR + Camera | [BEVFusion](https://arxiv.org/abs/2205.13542) |

### End-to-End Planning (`WorkIng_planning`)

| Model | Reference |
|-------|-----------|
| VAD (Base / Tiny) | [VAD](https://arxiv.org/abs/2303.12077) |
| UniAD (Base / Tiny) | [UniAD](https://arxiv.org/abs/2212.10156) |

### Sim2Real 2D Instance Segmentation

Trained on WorkIng-CARLA, evaluated zero-shot on real [ROADWork](https://github.com/anuragxel/roadwork-dataset) images.

| Model | Framework | Reference |
|-------|-----------|-----------|
| Mask R-CNN | [mmdetection](https://github.com/open-mmlab/mmdetection) (`3rdparty/mmdetection2d`) | [Mask R-CNN](https://arxiv.org/abs/1703.06870) |
| Mask DINO | [MaskDINO](https://github.com/IDEA-Research/MaskDINO) (`3rdparty/MaskDINO`) | [Mask DINO](https://arxiv.org/abs/2206.02777) |

---

## Quick Start

### 1. Install

```bash
conda create -n working python=3.9 -y
conda activate working
git submodule update --init --recursive
# See docs/INSTALL.md for the full step-by-step guide
```

### 2. Prepare data

```bash
export CARLA_DATASET_ROOT=/path/to/WorkIng-CARLA
export HIGHWAY_DATASET_ROOT=/path/to/WorkIng-Highway
export PLANNING_DATASET_ROOT=/path/to/planning_dataset

# CARLA perception dataset (use SEQ_NAME=day / night for WorkIng-Highway)
SEQ_NAME=carla bash dataset_scripts/create_working_perception_dataset.sh

# CARLA planning dataset
SEQ_NAME=carla bash dataset_scripts/create_working_planning_dataset.sh
```

### 3. Train

```bash
# Perception — BEVFusion on CARLA, 8 GPUs
cd WorkIng_perception
bash tools/dist_train.sh configs/BEVFusion/carla/carla_bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-working-3d.py 8

# Planning — VAD-Base on CARLA, 8 GPUs
cd WorkIng_planning
bash adzoo/vad/dist_train.sh adzoo/vad/configs/VAD/VAD_base_e2e_carla.py 8
```

### 4. Evaluate

```bash
# Perception
cd WorkIng_perception
bash tools/dist_test.sh <config> <checkpoint> <num_gpus>

# Planning
cd WorkIng_planning
bash adzoo/vad/dist_test.sh <config> <checkpoint> <num_gpus>
```

---

## Citation

If you use WorkIng in your research, please cite our paper ([arXiv:2610.41772](https://arxiv.org/abs/2610.41772), accepted to WACV 2027):

```bibtex
@misc{xie2026working,
  title         = {{WorkIng}: A Real-World and Synthetic Highway Work-Zone Benchmark Dataset for Autonomous Navigation},
  author        = {Xie, Xujun and R{\"o}{\ss}le, Dominik and Mohan, Adithya and Cremers, Daniel and Sch{\"o}n, Torsten},
  year          = {2026},
  eprint        = {2610.41772},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.41772}
}
```

---

## Acknowledgements

- [mmdetection3d](https://github.com/open-mmlab/mmdetection3d)
- [BEVFusion (MIT)](https://github.com/mit-han-lab/bevfusion)
- [VAD](https://github.com/hustvl/VAD)
- [UniAD](https://github.com/OpenDriveLab/UniAD)
- [ROADWork Dataset](https://github.com/anuragxel/roadwork-dataset)
- [MaskDINO](https://github.com/IDEA-Research/MaskDINO)
- [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
- [CARLA Simulator](https://carla.org)
