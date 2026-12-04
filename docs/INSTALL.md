# Environment Setup

## Prerequisites

- Linux (Ubuntu 20.04+)
- NVIDIA GPU with CUDA 11.7 compatible driver (driver ≥ 515.x)
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda

## 1. Create Conda Environment

```bash
conda create -n working python=3.9 -y
conda activate working
```

Fetch the third-party submodules (only needed for the sim2real 2D segmentation experiment):

```bash
git submodule update --init --recursive
```

## 2. Install PyTorch (CUDA 11.7)

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
```

## 3. Install MMCV

```bash
pip install mmcv==2.0.0rc4 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
```

> **Note:** `mmcv-full` (pre-built wheels) is no longer maintained; use the link above for the correct cu117/torch1.13 build.

## 4. Install WorkIng\_perception

`WorkIng_perception` is a custom fork of [mmdetection3d](https://github.com/open-mmlab/mmdetection3d). It includes BEVFusion and requires CUDA extension compilation.

```bash
cd WorkIng_perception
pip install -r requirements.txt
pip install -e .       # compiles BEVFusion CUDA extensions
cd ..
```

This registers the package as `bev-pool` in editable mode so local changes take effect immediately.

## 5. Install WorkIng\_planning

`WorkIng_planning` contains a custom mmcv fork with additional CUDA ops (`iou3d_cuda`, `roiaware_pool3d_ext`) and the `adzoo` model zoo (e.g. VAD).

```bash
cd WorkIng_planning
pip install -r requirements.txt
pip install -e .       # compiles custom mmcv CUDA extensions
cd ..
```

> **Important:** This installs a custom `mmcv` (v0.0.1) that overrides the one installed in step 3. If you need to switch between pure perception work (using mmcv 2.0.0rc4) and planning work, consider using separate conda environments or reinstalling the appropriate mmcv after switching.

## 6. Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

## 7. CARLA Setup (for Data Collection Only)

The CARLA Python API cannot be installed from PyPI. Download CARLA 0.9.15 from the [official releases](https://github.com/carla-simulator/carla/releases/tag/0.9.15) and install the wheel manually:

```bash
# After extracting the CARLA archive:
pip install <CARLA_ROOT>/PythonAPI/carla/dist/carla-0.9.15-cp39-cp39-linux_x86_64.whl
```

Set the environment variable so scripts can locate the CARLA server:

```bash
export CARLA_ROOT=/path/to/carla-0.9.15
```

See [DATASET.md, Section 2](DATASET.md#2-working-carla-data-collection-optional) for data collection details.

## 8. Sim2Real 2D Segmentation (Optional)

Mask R-CNN and Mask DINO run in their own upstream code bases. Install them in a **separate** environment, because they need a newer `mmcv`/`detectron2` than the 3D stack above:

- Mask R-CNN: follow the [mmdetection installation guide](https://mmdetection.readthedocs.io/en/latest/get_started.html), then `pip install -e 3rdparty/mmdetection2d`
- Mask DINO: follow [3rdparty/MaskDINO/INSTALL.md](https://github.com/IDEA-Research/MaskDINO/blob/main/INSTALL.md) (requires detectron2)

## Verify Installation

```bash
python -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.version.cuda)"
python -c "import mmdet3d; print('mmdet3d:', mmdet3d.__version__)"
python -c "import mmcv; print('mmcv:', mmcv.__version__)"
```

Expected output:
```
torch: 1.13.1+cu117 | CUDA: 11.7
mmdet3d: 1.4.0
mmcv: 0.0.1   # or 2.0.0rc4 if step 5 was skipped
```
