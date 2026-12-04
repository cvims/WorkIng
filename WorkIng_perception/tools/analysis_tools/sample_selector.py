# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
sample_selector.py

Statistical analysis of 3D detection results across:
  1. TIDE-style error decomposition (Cls / Loc / Bkg / Miss / Dupe)
  2. Distance-stratified performance  (0–20 m / 20–40 m / 40–60 m)
  3. Occlusion / point-density breakdown (sparse / medium / dense)
  4. Per-class precision / recall / ATE
  5. Confidence calibration (reliability diagram + ECE)
  6. Stratified sample selection by error category

Matching: nuScenes-style 2-D centre-distance (default 2 m) — no IoU needed.

Usage:
  python tools/analysis_tools/sample_selector.py \\
      --results-root work_dirs/case_analysis \\
      --data-root    data/nuscenes-working \\
      --out          work_dirs/case_analysis/sample_stats.json \\
      --score-thr 0.3 --match-dist 2.0 --loc-dist 4.0 --topk 5

See detection_analysis_methodology.md for interpretation guidance.
"""

import argparse
import json
import math
import os
import pickle
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODELS = ['CenterPoint', 'PETR', 'BEVFusion']
SPLITS = ['day', 'night']

IDX_TO_CLASS = {
    0: 'car', 1: 'truck', 2: 'trailer', 3: 'bus',
    4: 'bicycle', 5: 'motorcycle', 6: 'pedestrian', 7: 'barrier',
}

DIST_BINS   = [(0, 20), (20, 40), (40, 60)]
DIST_LABELS = ['0-20m', '20-40m', '40-60m']

DENSITY_BINS   = [(1, 5), (6, 20), (21, 10000)]
DENSITY_LABELS = ['sparse(1-5)', 'medium(6-20)', 'dense(>20)']

CAL_N_BINS = 10   # reliability diagram bins


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------

def quat_to_yaw(w, x, y, z) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rot_matrix_to_yaw(R) -> float:
    return math.atan2(R[1][0], R[0][0])


def pred_centre_lidar(translation, rotation_wxyz, ego2lidar: np.ndarray) -> np.ndarray:
    """Return (x, y, z) of prediction in LiDAR frame."""
    tx, ty, tz = translation
    pos = ego2lidar @ np.array([tx, ty, tz, 1.0])
    return pos[:3]


def gt_centre_lidar(bbox_3d) -> np.ndarray:
    """[cx, cy, cz, dx, dy, dz, yaw] → centre (x, y, z)."""
    return np.array(bbox_3d[:3])


def bev_dist(a: np.ndarray, b: np.ndarray) -> float:
    """2-D (BEV) Euclidean distance between two 3-D points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def ego_dist(centre: np.ndarray) -> float:
    """Distance from ego (origin) in BEV."""
    return math.sqrt(centre[0] ** 2 + centre[1] ** 2)


# ---------------------------------------------------------------------------
# Matching: centre-distance greedy (nuScenes style)
# ---------------------------------------------------------------------------

def match_predictions(gt_list: list, pred_list: list,
                      match_dist: float, loc_dist: float) -> dict:
    """
    Greedy match: sort preds by score descending, match each to nearest
    unmatched GT of the same class within match_dist.

    Returns per-prediction and per-GT assignment dicts.

    gt_list  : [{'centre': np.array, 'class': str, 'lidar_pts': int,
                  'bbox_3d': list}, ...]
    pred_list: [{'centre': np.array, 'class': str, 'score': float,
                  'translation': list, 'size': list, 'rotation': list}, ...]
    """
    preds_sorted = sorted(pred_list, key=lambda p: p['score'], reverse=True)

    gt_matched  = [False] * len(gt_list)   # GT claimed by a TP
    pred_result = []                        # one entry per pred

    for pred in preds_sorted:
        best_dist  = float('inf')
        best_idx   = -1
        best_same_class = True

        for gi, gt in enumerate(gt_list):
            if gt_matched[gi]:
                continue
            d = bev_dist(pred['centre'], gt['centre'])
            if d < best_dist:
                best_dist = d
                best_idx  = gi
                best_same_class = (pred['class'] == gt['class'])

        if best_idx >= 0 and best_dist <= match_dist and best_same_class:
            # TP
            gt_matched[best_idx] = True
            gt_centre = gt_list[best_idx]['centre']
            ate = bev_dist(pred['centre'], gt_centre)
            pred_result.append({
                'error_type': 'TP',
                'score': pred['score'],
                'class': pred['class'],
                'gt_class': gt_list[best_idx]['class'],
                'ate': ate,
                'gt_dist': ego_dist(gt_centre),
                'gt_lidar_pts': gt_list[best_idx]['lidar_pts'],
            })
        elif best_idx >= 0 and best_dist <= match_dist and not best_same_class:
            # Cls error: right place, wrong class
            gt_matched[best_idx] = True
            pred_result.append({
                'error_type': 'Cls',
                'score': pred['score'],
                'class': pred['class'],
                'gt_class': gt_list[best_idx]['class'],
                'ate': bev_dist(pred['centre'], gt_list[best_idx]['centre']),
                'gt_dist': ego_dist(gt_list[best_idx]['centre']),
                'gt_lidar_pts': gt_list[best_idx]['lidar_pts'],
            })
        else:
            # Check Loc error: same-class GT exists within loc_dist
            loc_match = False
            for gi, gt in enumerate(gt_list):
                if gt_matched[gi]:
                    continue
                if pred['class'] == gt['class']:
                    d = bev_dist(pred['centre'], gt['centre'])
                    if match_dist < d <= loc_dist:
                        loc_match = True
                        break
            pred_result.append({
                'error_type': 'Loc' if loc_match else 'Bkg',
                'score': pred['score'],
                'class': pred['class'],
                'gt_class': None,
                'ate': None,
                'gt_dist': None,
                'gt_lidar_pts': None,
            })

    # Miss: unmatched GTs
    miss_list = [gt_list[i] for i, m in enumerate(gt_matched) if not m]

    return pred_result, miss_list


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def compute_calibration(all_scores: list, all_is_tp: list,
                        n_bins: int = CAL_N_BINS) -> dict:
    """
    Reliability diagram data + ECE.
    all_scores, all_is_tp: parallel lists over all predictions above threshold.
    """
    if not all_scores:
        return {'ece': None, 'bins': []}

    scores  = np.array(all_scores)
    is_tp   = np.array(all_is_tp, dtype=float)
    edges   = np.linspace(0.0, 1.0, n_bins + 1)
    bins    = []
    ece_sum = 0.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (scores >= lo) & (scores < hi)
        if mask.sum() == 0:
            continue
        conf = float(scores[mask].mean())
        acc  = float(is_tp[mask].mean())
        frac = int(mask.sum())
        bins.append({'score_lo': round(lo, 2), 'score_hi': round(hi, 2),
                     'n': frac, 'mean_score': round(conf, 4),
                     'frac_tp': round(acc, 4)})
        ece_sum += (frac / len(scores)) * abs(acc - conf)

    return {'ece': round(ece_sum, 4), 'bins': bins}


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def dist_bin(d) -> str:
    for (lo, hi), lbl in zip(DIST_BINS, DIST_LABELS):
        if lo <= d < hi:
            return lbl
    return DIST_LABELS[-1]


def density_bin(pts) -> str:
    for (lo, hi), lbl in zip(DENSITY_BINS, DENSITY_LABELS):
        if lo <= pts <= hi:
            return lbl
    return DENSITY_LABELS[-1]


def empty_counts():
    return {'TP': 0, 'FP': 0, 'FN': 0}


def precision_recall(c: dict) -> dict:
    tp = c['TP']
    prec = tp / max(tp + c['FP'], 1)
    rec  = tp / max(tp + c['FN'], 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-6)
    return {'precision': round(prec, 4), 'recall': round(rec, 4),
            'f1': round(f1, 4), **c}


# ---------------------------------------------------------------------------
# Per-model / per-split analysis
# ---------------------------------------------------------------------------

def analyse(gt_map: dict, preds_map: dict,
            score_thr: float, match_dist: float,
            loc_dist: float, topk: int,
            ego2lidar_map: dict) -> dict:
    """
    Run full analysis over all tokens.

    ego2lidar_map: {token: np.ndarray 4×4}  (one per sample)
    Returns the full stats dict for one (model, split) pair.
    """
    # Accumulators
    tide          = defaultdict(int)    # error type → count
    by_dist       = {l: empty_counts() for l in DIST_LABELS}
    by_density    = {l: empty_counts() for l in DENSITY_LABELS}
    by_class      = defaultdict(lambda: defaultdict(int))
    ate_by_class  = defaultdict(list)
    cal_scores    = []
    cal_is_tp     = []

    # Per-sample info for stratified selection
    per_sample = []

    for token, sample in gt_map.items():
        ego2lidar = ego2lidar_map.get(token)
        if ego2lidar is None:
            continue

        # Build GT list
        gt_list = []
        for inst in sample['instances']:
            pts = inst.get('num_lidar_pts', 0)
            if pts == 0:
                continue
            name = IDX_TO_CLASS.get(inst['bbox_label_3d'], 'car')
            gt_list.append({
                'centre':    gt_centre_lidar(inst['bbox_3d']),
                'class':     name,
                'lidar_pts': pts,
                'bbox_3d':   inst['bbox_3d'],
            })

        # Build pred list
        pred_list = []
        for pred in preds_map.get(token, []):
            if pred['detection_score'] < score_thr:
                continue
            centre = pred_centre_lidar(
                pred['translation'], pred['rotation'], ego2lidar
            )
            pred_list.append({
                'centre':   centre,
                'class':    pred['detection_name'],
                'score':    pred['detection_score'],
                'translation': pred['translation'],
                'size':     pred['size'],
                'rotation': pred['rotation'],
            })

        # Match
        pred_results, miss_list = match_predictions(
            gt_list, pred_list, match_dist, loc_dist
        )

        # Accumulate TIDE / calibration / class / distance / density
        sample_tp = sample_fp = sample_fn = 0
        sample_tide = defaultdict(int)

        for pr in pred_results:
            et = pr['error_type']
            tide[et] += 1
            sample_tide[et] += 1

            is_tp = (et == 'TP')
            cal_scores.append(pr['score'])
            cal_is_tp.append(is_tp)

            if is_tp:
                sample_tp += 1
                cl = pr['class']
                by_class[cl]['TP'] += 1
                ate_by_class[cl].append(pr['ate'])
                db = dist_bin(pr['gt_dist'])
                by_dist[db]['TP'] += 1
                den = density_bin(pr['gt_lidar_pts'])
                by_density[den]['TP'] += 1
            elif et in ('Bkg', 'Loc', 'Cls'):
                sample_fp += 1
                by_class[pr['class']]['FP'] += 1
                db_pred = dist_bin(ego_dist(pred_list[0]['centre'])) \
                    if pred_list else DIST_LABELS[-1]
                # FP does not have a GT distance; skip distance/density breakdown
            # Dupe not used in current simplified matcher

        for miss in miss_list:
            tide['Miss'] += 1
            sample_tide['Miss'] += 1
            sample_fn += 1
            cl = miss['class']
            by_class[cl]['FN'] += 1
            db = dist_bin(ego_dist(miss['centre']))
            by_dist[db]['FN'] += 1
            den = density_bin(miss['lidar_pts'])
            by_density[den]['FN'] += 1

        # Compute per-sample F1 for stratified selection
        prec = sample_tp / max(sample_tp + sample_fp, 1)
        rec  = sample_tp / max(sample_tp + sample_fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-6)

        # Barrier-specific tracking
        sample_barrier_gt = sum(1 for g in gt_list if g['class'] == 'barrier')
        sample_barrier_tp = sum(1 for pr in pred_results
                                if pr['error_type'] == 'TP' and pr['class'] == 'barrier')
        sample_barrier_fn = sum(1 for m in miss_list if m['class'] == 'barrier')

        per_sample.append({
            'token':          token,
            'n_gt':           len(gt_list),
            'n_pred':         len(pred_results),
            'TP':             sample_tp,
            'FP':             sample_fp,
            'FN':             sample_fn,
            'n_fn_far':       sum(1 for m in miss_list
                                  if dist_bin(ego_dist(m['centre'])) == DIST_LABELS[-1]),
            'n_fn_sparse':    sum(1 for m in miss_list
                                  if density_bin(m['lidar_pts']) == DENSITY_LABELS[0]),
            'n_bkg_fp':       sample_tide.get('Bkg', 0),
            'n_cls_err':      sample_tide.get('Cls', 0),
            'n_barrier_gt':   sample_barrier_gt,
            'n_barrier_tp':   sample_barrier_tp,
            'n_barrier_fn':   sample_barrier_fn,
            'f1':             round(f1, 4),
            'recall':         round(rec, 4),
            'precision':      round(prec, 4),
        })

    # ── Aggregate results ────────────────────────────────────────────────────
    total_preds = sum(tide.values()) - tide['Miss']
    tide_pct = {k: round(v / max(total_preds, 1), 4)
                for k, v in tide.items() if k != 'Miss'}
    total_fn = tide['Miss']
    tide_pct['Miss'] = round(total_fn / max(len(gt_map), 1), 4)

    per_class_out = {}
    for cl, counts in by_class.items():
        tp = counts.get('TP', 0)
        fp = counts.get('FP', 0)
        fn = counts.get('FN', 0)
        ate_vals = ate_by_class.get(cl, [])
        per_class_out[cl] = {
            **precision_recall({'TP': tp, 'FP': fp, 'FN': fn}),
            'ate_mean': round(float(np.mean(ate_vals)), 4) if ate_vals else None,
            'n_gt': tp + fn,
        }

    calibration = compute_calibration(cal_scores, cal_is_tp)

    # ── Stratified sample selection ──────────────────────────────────────────
    eligible = [s for s in per_sample if s['n_gt'] >= 2]

    def top(key, reverse=True, n=topk):
        return [s['token'] for s in
                sorted(eligible, key=lambda x: x[key], reverse=reverse)[:n]]

    barrier_eligible = [s for s in per_sample if s['n_barrier_gt'] >= 1]

    def barrier_top(key, reverse=True, n=topk):
        return [s['token'] for s in
                sorted(barrier_eligible, key=lambda x: x[key], reverse=reverse)[:n]]

    selected = {
        'good_tp_rich':    top('recall',         reverse=True),
        'bad_fn_far':      top('n_fn_far',       reverse=True),
        'bad_fn_sparse':   top('n_fn_sparse',    reverse=True),
        'bad_fp_bkg':      top('n_bkg_fp',       reverse=True),
        'bad_cls_error':   top('n_cls_err',      reverse=True),
        'bad_overall':     top('f1',             reverse=False),
        'barrier_good':    barrier_top('n_barrier_tp', reverse=True),
        'barrier_bad':     barrier_top('n_barrier_fn', reverse=True),
    }

    # Overall aggregate
    all_tp = sum(s['TP'] for s in per_sample)
    all_fp = sum(s['FP'] for s in per_sample)
    all_fn = sum(s['FN'] for s in per_sample)

    return {
        'aggregate':    precision_recall({'TP': all_tp, 'FP': all_fp, 'FN': all_fn}),
        'tide':         {'counts': dict(tide), 'pct': tide_pct},
        'by_distance':  {l: precision_recall(c) for l, c in by_dist.items()},
        'by_density':   {l: precision_recall(c) for l, c in by_density.items()},
        'per_class':    per_class_out,
        'calibration':  calibration,
        'selected_tokens': selected,
        'per_sample':   sorted(per_sample, key=lambda s: s['f1']),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_gt(data_root: str, split: str):
    pkl = os.path.join(data_root, split, 'nuscenes-working_infos_test.pkl')
    with open(pkl, 'rb') as f:
        raw = pickle.load(f)
    gt_map        = {s['token']: s for s in raw['data_list']}
    ego2lidar_map = {}
    for s in raw['data_list']:
        l2e = np.array(s['lidar_points']['lidar2ego'])
        ego2lidar_map[s['token']] = np.linalg.inv(l2e)
    return gt_map, ego2lidar_map


def load_preds(results_root: str, model: str, split: str) -> dict:
    p = os.path.join(results_root, model, split,
                     'results_nusc', 'pred_instances_3d', 'results_nusc.json')
    with open(p) as f:
        return json.load(f)['results']


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results-root',  default='work_dirs/case_analysis')
    p.add_argument('--data-root',     default='data/nuscenes-working')
    p.add_argument('--out',           default=None,
                   help='Output JSON path. Defaults to sample_stats.json or '
                        'sample_stats_barrier.json when --barrier-focus is set.')
    p.add_argument('--score-thr',     type=float, default=0.3,
                   help='Prediction score threshold')
    p.add_argument('--match-dist',    type=float, default=2.0,
                   help='BEV centre distance (m) for TP matching')
    p.add_argument('--loc-dist',      type=float, default=4.0,
                   help='Extended distance to classify Loc vs Bkg errors')
    p.add_argument('--topk',          type=int,   default=20,
                   help='Samples per selection category')
    p.add_argument('--barrier-focus', action='store_true',
                   help='Work-zone mode: restrict analysis to tokens that '
                        'contain at least one visible barrier GT instance. '
                        'All categories (good/bad/cross-model) are then '
                        'computed only within this work-zone subset.')
    return p.parse_args()


def _is_workzone(sample: dict) -> bool:
    """True if the sample contains at least one visible barrier instance."""
    barrier_idx = {k for k, v in IDX_TO_CLASS.items() if v == 'barrier'}
    return any(
        inst['bbox_label_3d'] in barrier_idx and inst.get('num_lidar_pts', 0) > 0
        for inst in sample.get('instances', [])
    )


def main():
    args = parse_args()

    # Resolve output path
    if args.out is None:
        fname = 'sample_stats_barrier.json' if args.barrier_focus \
                else 'sample_stats.json'
        args.out = os.path.join(args.results_root, fname)

    output = {}

    for split in SPLITS:
        print(f'\n{"="*60}')
        print(f'  SPLIT: {split.upper()}')
        if args.barrier_focus:
            print(f'  MODE : work-zone (barrier-focus)')
        print(f'{"="*60}')
        gt_map, ego2lidar_map = load_gt(args.data_root, split)

        if args.barrier_focus:
            gt_map = {t: s for t, s in gt_map.items() if _is_workzone(s)}
            ego2lidar_map = {t: ego2lidar_map[t] for t in gt_map
                             if t in ego2lidar_map}
            print(f'  [workzone filter] {len(gt_map)} tokens '
                  f'contain barrier GT (out of original dataset)')

        output[split] = {}

        for model in MODELS:
            json_path = os.path.join(
                args.results_root, model, split,
                'results_nusc', 'pred_instances_3d', 'results_nusc.json'
            )
            if not os.path.exists(json_path):
                print(f'  [{model}] results not found — skipping')
                continue

            print(f'\n  [{model}]')
            preds_map = load_preds(args.results_root, model, split)
            stats = analyse(gt_map, preds_map,
                            args.score_thr, args.match_dist,
                            args.loc_dist, args.topk,
                            ego2lidar_map)

            agg = stats['aggregate']
            print(f'    Overall  P={agg["precision"]:.3f}  '
                  f'R={agg["recall"]:.3f}  F1={agg["f1"]:.3f}')

            tide = stats['tide']['counts']
            print(f'    TIDE     TP={tide.get("TP",0)}  '
                  f'Cls={tide.get("Cls",0)}  Loc={tide.get("Loc",0)}  '
                  f'Bkg={tide.get("Bkg",0)}  Miss={tide.get("Miss",0)}')

            print(f'    ECE      {stats["calibration"]["ece"]}')

            print('    Distance recall:')
            for lbl, v in stats['by_distance'].items():
                print(f'      {lbl:<12} R={v["recall"]:.3f}  '
                      f'TP={v["TP"]:4d}  FN={v["FN"]:4d}')

            print('    Density recall:')
            for lbl, v in stats['by_density'].items():
                print(f'      {lbl:<20} R={v["recall"]:.3f}  '
                      f'TP={v["TP"]:4d}  FN={v["FN"]:4d}')

            output[split][model] = stats

        # ── Cross-model comparison (all models in this split processed) ──────
        model_sample_map = {
            m: {s['token']: s for s in output[split][m]['per_sample']}
            for m in MODELS if m in output[split]
        }
        available = list(model_sample_map.keys())
        if len(available) >= 2:
            common = set.intersection(*[set(d.keys()) for d in model_sample_map.values()])
            comparison = []
            for token in common:
                f1_by_model = {m: model_sample_map[m][token]['f1'] for m in available}
                vals        = list(f1_by_model.values())
                spread      = round(max(vals) - min(vals), 4)
                comparison.append({
                    'token':       token,
                    'f1_by_model': f1_by_model,
                    'best_model':  max(f1_by_model, key=f1_by_model.get),
                    'worst_model': min(f1_by_model, key=f1_by_model.get),
                    'f1_spread':   spread,
                    'n_gt':        model_sample_map[available[0]][token]['n_gt'],
                })
            comparison.sort(key=lambda x: x['f1_spread'], reverse=True)
            eligible = [c for c in comparison if c['n_gt'] >= 2]

            output[split]['cross_model'] = {
                'model_diverge': eligible[:args.topk],
                'all_good': sorted(
                    [c for c in eligible if min(c['f1_by_model'].values()) > 0.7],
                    key=lambda x: -sum(x['f1_by_model'].values())
                )[:args.topk],
                'all_bad': sorted(
                    [c for c in eligible if max(c['f1_by_model'].values()) < 0.3],
                    key=lambda x: sum(x['f1_by_model'].values())
                )[:args.topk],
            }
            cm = output[split]['cross_model']
            print(f'\n  [Cross-model]  diverge={len(cm["model_diverge"])}'
                  f'  all_good={len(cm["all_good"])}'
                  f'  all_bad={len(cm["all_bad"])}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\nSaved: {args.out}')


if __name__ == '__main__':
    main()
