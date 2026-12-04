# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

import numpy as np
import torch
from mmdet3d.registry import TRANSFORMS
from mmdet3d.datasets.transforms.formating import Pack3DDetInputs, to_tensor

@TRANSFORMS.register_module()
class PackSim2RealInputs(Pack3DDetInputs):
    def transform(self, results: dict) -> dict:
        # results['img'] is a list here, which the parent class packs as usual
        packed_results = super().transform(results)
        inputs = packed_results['inputs']

        if 'img_sim' in results:
            if isinstance(results['img_sim'], list):
                # multi-view: stack to (N, H, W, C), then permute to (N, C, H, W)
                imgs_sim = np.stack(results['img_sim'], axis=0)
                if imgs_sim.flags.c_contiguous:
                    imgs_sim = to_tensor(imgs_sim).permute(0, 3, 1, 2).contiguous()
                else:
                    imgs_sim = to_tensor(
                        np.ascontiguousarray(imgs_sim.transpose(0, 3, 1, 2)))
                inputs['img_sim'] = imgs_sim
            else:
                # single view
                img_sim = results['img_sim']
                if len(img_sim.shape) < 3:
                    img_sim = np.expand_dims(img_sim, -1)
                if img_sim.flags.c_contiguous:
                    img_sim_tensor = to_tensor(img_sim).permute(2, 0, 1).contiguous()
                else:
                    img_sim_tensor = to_tensor(
                        np.ascontiguousarray(img_sim.transpose(2, 0, 1)))
                inputs['img_sim'] = img_sim_tensor
                
        packed_results['inputs'] = inputs
        
        return packed_results