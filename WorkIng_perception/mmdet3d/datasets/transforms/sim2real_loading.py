# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import mmcv
import numpy as np
from mmcv.transforms.base import BaseTransform
from mmdet3d.registry import TRANSFORMS

@TRANSFORMS.register_module()
class LoadSim2RealImages(BaseTransform):
    def __init__(self, to_float32: bool = False, color_type: str = 'color'):
        self.to_float32 = to_float32
        self.color_type = color_type

    def transform(self, results: dict) -> dict:
        real_paths = results['img_filename']
        imgs_real = [mmcv.imread(p, self.color_type) for p in real_paths]
        
        sim_paths = results['img_filename_sim']
        imgs_sim = [mmcv.imread(p, self.color_type) for p in sim_paths]
        
        if self.to_float32:
            imgs_real = [img.astype(np.float32) for img in imgs_real]
            imgs_sim = [img.astype(np.float32) for img in imgs_sim]
            
        # Keep lists (no stacking), consistent with mmdet3d's loading.py
        results['img'] = imgs_real
        results['img_sim'] = imgs_sim

        results['img_shape'] = [img.shape[:2] for img in imgs_real]
        results['ori_shape'] = [img.shape[:2] for img in imgs_real]
        results['img_fields'] = ['img', 'img_sim']
        
        return results