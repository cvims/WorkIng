# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""Validate the dataset + pipeline of a UniAD config without building the network.

Per sample it runs the exact train/test pipeline (image loading, augmentation,
GT generation, union2one) and checks:
  * exceptions, None samples (silently resampled by __getitem__ during training)
  * NaN / Inf in every tensor / array of the output
  * GT sanity: box count, label range, fut/past traj shapes and finiteness
  * (train only) GT future trajectories through the casadi nonlinear smoother, using
    the GT boxes as stand-in for track predictions; a solver failure here is the
    crash seen in training (motion_head.compute_matched_gt_traj).

Usage (from WorkIng_planning/):
  python tools/check_data_pipeline.py adzoo/uniad/configs/stage2_e2e/tiny_e2e_workIng.py \
      --split train --workers 8 [--max-samples 200] [--out report.json]
"""
import argparse
import json
import os
import sys
import traceback
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcv.datasets import build_dataset  # noqa: E402
from mmcv.utils import Config  # noqa: E402


class StubImageLoader:
    """Stands in for LoadMultiViewImageFromFilesInCeph in fast mode: same output keys,
    tiny arrays. Image decoding and augmentation dominate the runtime (~0.75 s/frame) and
    are irrelevant for GT validation; image files are checked separately by check_images."""
    def __init__(self, n_views=6, hw=(16, 16)):
        self.n_views, self.hw = n_views, hw

    def __call__(self, results):
        h, w = self.hw
        n = len(results['img_filename'])
        results['filename'] = results['img_filename']
        results['img'] = [np.zeros((h, w, 3), np.float32) for _ in range(n)]
        shape = (h, w, 3, n)
        results['img_shape'] = results['ori_shape'] = results['pad_shape'] = shape
        results['scale_factor'] = 1.0
        results['img_norm_cfg'] = dict(mean=np.zeros(3, np.float32), std=np.ones(3, np.float32), to_rgb=False)
        return results


def _check_frame_images(args):
    i, paths = args
    from PIL import Image
    bad, sizes = [], set()
    for cam, path in paths:
        try:
            if os.path.getsize(path) == 0:
                bad.append(f'{cam}: empty file {path}')
                continue
            with Image.open(path) as im:   # header only, no full decode
                sizes.add(im.size)
        except Exception as e:  # noqa: BLE001
            bad.append(f'{cam}: {type(e).__name__} {path}')
    return i, bad, sizes


def check_images(ds, workers):
    """Every camera file of every frame, once (training windows overlap 4x)."""
    from multiprocessing import Pool
    jobs = []
    for i, info in enumerate(ds.data_infos):
        cams = [(c, os.path.join(ds.data_root, s['data_path'])) for c, s in info['sensors'].items() if 'CAM' in c]
        jobs.append((i, cams))
    bad, sizes = [], Counter()
    with Pool(workers) as pool:
        for i, b, sz in pool.imap_unordered(_check_frame_images, jobs, chunksize=16):
            bad += [(i, x) for x in b]
            for z in sz:
                sizes[z] += 1
    return bad, sizes


def to_np(x):
    if hasattr(x, 'tensor'):  # LiDARInstance3DBoxes
        x = x.tensor
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    return None


def walk(obj, prefix=''):
    """Yield (name, ndarray) for every numeric leaf of a (nested) sample."""
    if hasattr(obj, 'data') and obj.__class__.__name__ == 'DataContainer':
        obj = obj.data
    arr = to_np(obj)
    if arr is not None:
        yield prefix, arr
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk(v, f'{prefix}[{i}]')


class Checker(torch.utils.data.Dataset):
    def __init__(self, dataset, train, smooth, smoother_cfg=None):
        self.ds, self.train, self.smooth = dataset, train, smooth
        self.smoother_cfg = smoother_cfg or {}

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        res = dict(idx=idx, problems=[], stats={})
        try:
            if self.train and self.ds.train_indices is not None:
                idx = self.ds.train_indices[idx]   # same index space as training
            data = (self.ds.prepare_train_data(idx) if self.train
                    else self.ds.prepare_test_data(idx))
        except Exception:
            res['problems'].append('exception: ' + traceback.format_exc().strip().splitlines()[-1])
            res['trace'] = traceback.format_exc()
            return res
        if data is None:
            res['problems'].append('none_sample')
            return res
        for name, arr in walk(data):
            if arr.dtype.kind == 'f' and not np.isfinite(arr).all():
                res['problems'].append(f'nonfinite:{name}')
        if self.train:
            self._check_gt(data, res)
        return res

    def _check_gt(self, data, res):
        if 'gt_fut_traj' in data:
            self._check_gt_uniad(data, res)
        else:
            self._check_gt_vad(data, res)

    def _check_gt_vad(self, data, res):
        st = res['stats']
        boxes = to_np(data['gt_bboxes_3d'].data)
        labels = to_np(data['gt_labels_3d'].data)
        attr = to_np(data['gt_attr_labels'].data)
        st['n_boxes'] = int(len(boxes))
        st['img_shape'] = list(data['img'].data.shape)
        if len(boxes) == 0:
            res['problems'].append('no_gt_boxes')
            return
        if len(attr) != len(boxes) or len(labels) != len(boxes):
            res['problems'].append(f'len mismatch boxes {len(boxes)} labels {len(labels)} attr {len(attr)}')
            return
        if labels.max() >= len(self.ds.CLASSES):
            res['problems'].append('label_out_of_range')
        fut = attr[:, :2 * self.ds.future_frames]     # per-step offsets of each object
        if np.abs(fut).max() > 100:
            res['problems'].append(f'agent_fut_offset_huge {np.abs(fut).max():.0f}m')
        for k in ('ego_fut_trajs', 'ego_his_trajs'):
            if k in data:
                a = to_np(data[k].data)
                if np.abs(a).max() > 100:
                    res['problems'].append(f'{k}_huge {np.abs(a).max():.0f}m')
        if 'ego_fut_masks' in data:
            st['ego_fut_valid_steps'] = float(to_np(data['ego_fut_masks'].data).sum())
        if boxes.shape[1] >= 9:
            st['max_speed'] = float(np.linalg.norm(boxes[:, -2:], axis=1).max())

    def _check_gt_uniad(self, data, res):
        st = res['stats']
        boxes = data['gt_bboxes_3d'].data[-1].tensor.numpy()
        labels = data['gt_labels_3d'].data[-1].numpy()
        fut = data['gt_fut_traj'].data.numpy()
        fut_m = data['gt_fut_traj_mask'].data.numpy()
        st['n_boxes'] = int(len(boxes))
        st['n_valid_labels'] = int((labels >= 0).sum())
        st['img_shape'] = list(data['img'].data.shape)
        if len(boxes) == 0:
            res['problems'].append('no_gt_boxes')
            return
        if len(fut) != len(boxes):
            res['problems'].append(f'fut_traj_len {len(fut)} != boxes {len(boxes)}')
            return
        if labels.max() >= len(self.ds.CLASSES):
            res['problems'].append('label_out_of_range')
        if np.abs(boxes[:, :2]).max() > 200:
            res['problems'].append(f'box_far_away {np.abs(boxes[:, :2]).max():.0f}m')
        if np.abs(fut).max() > 500:
            res['problems'].append(f'fut_traj_huge {np.abs(fut).max():.0f}m')
        if boxes.shape[1] >= 9:
            st['max_speed'] = float(np.linalg.norm(boxes[:, -2:], axis=1).max())
        if self.smooth:
            self._check_smoother(boxes, fut, fut_m, res)

    def _check_smoother(self, boxes, fut, fut_m, res):
        from mmcv.models.dense_heads.motion_head_plugin.motion_utils import nonlinear_smoother
        # GT boxes stand in for the (unknown at this stage) track predictions
        try:
            nonlinear_smoother(torch.from_numpy(boxes), torch.from_numpy(fut).float(),
                               torch.from_numpy(fut_m).float(), torch.from_numpy(boxes),
                               **self.smoother_cfg)
        except Exception as e:  # noqa: BLE001
            res['problems'].append('smoother_fail: ' + str(e).strip().splitlines()[-1][:120])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('--split', default='train', choices=['train', 'val', 'test'])
    p.add_argument('--workers', type=int, default=64)
    p.add_argument('--full', action='store_true', help='decode + augment real images (slow, ~0.75 s/frame)')
    p.add_argument('--max-samples', type=int, default=0, help='0 = all')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--no-smoother', action='store_true')
    p.add_argument('--out', default='')
    args = p.parse_args()

    cfg = Config.fromfile(args.config)
    split_cfg = getattr(cfg.data, args.split)
    split_cfg.pop('samples_per_gpu', None)   # dataloader arg; train.py pops it too
    ds = build_dataset(split_cfg)
    train = args.split == 'train'
    print(f'{args.split}: {len(ds)} samples, CLASSES={ds.CLASSES}')

    if not args.full:
        for k, t in enumerate(ds.pipeline.transforms):
            if type(t).__name__ in ('LoadMultiViewImageFromFilesInCeph', 'LoadMultiViewImageFromFiles'):
                ds.pipeline.transforms[k] = StubImageLoader()
        img_bad, img_sizes = check_images(ds, args.workers)
        print(f'image files: {len(img_bad)} problems; sizes (w,h): {dict(img_sizes)}')
        for i, msg in img_bad[:20]:
            print(f'  frame {i} folder {ds.data_infos[i]["folder"]}/{ds.data_infos[i]["frame_idx"]}: {msg}')

    idxs = list(range(0, len(ds), args.stride))
    if args.max_samples:
        idxs = idxs[:args.max_samples]
    smoother_cfg = dict(cfg.model.get('motion_head', {}).get('smoother_cfg', {}))
    print('smoother_cfg:', smoother_cfg or '(defaults)')
    chk = Checker(ds, train, train and not args.no_smoother, smoother_cfg)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(chk, idxs), batch_size=None, shuffle=False,
        num_workers=args.workers, collate_fn=lambda x: x)

    bad, kinds, nb = [], Counter(), []
    for n, r in enumerate(loader):
        if r['stats'].get('n_boxes') is not None:
            nb.append(r['stats']['n_boxes'])
        if r['problems']:
            bad.append(r)
            for pr in r['problems']:
                kinds[pr.split(':')[0].split(' ')[0]] += 1
            print(f"[{r['idx']}] {r['problems']}")
        if (n + 1) % 200 == 0:
            print(f'  ... {n + 1}/{len(idxs)} checked, {len(bad)} bad')

    print(f'\nchecked {len(idxs)} samples, {len(bad)} with problems' + ('' if args.full else f', {len(img_bad)} image-file problems'))
    for k, v in kinds.most_common():
        print(f'  {k}: {v}')
    if nb:
        nb = np.array(nb)
        print(f'GT boxes/sample: mean {nb.mean():.1f}, min {nb.min()}, max {nb.max()}, zero {int((nb == 0).sum())}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(bad, f, indent=1)
        print('report ->', args.out)
    sys.exit(1 if (bad or (not args.full and img_bad)) else 0)


if __name__ == '__main__':
    main()
