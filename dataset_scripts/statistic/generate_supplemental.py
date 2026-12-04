#!/usr/bin/env python3
# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
generate_supplemental.py — WorkIng Benchmark · Supplemental Material

Produces:
  docs/supplemental.html   interactive dark-themed gallery with metrics tables,
                            day/night tabs, lightbox zoom, and model comparison
  docs/supplemental.pdf    curated figure grids for print / paper submission

Run from the repository root (WorkIng/):
  python docs/generate_supplemental.py

All paths default to the standard project layout.
"""

import argparse
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Label maps
# ─────────────────────────────────────────────────────────────────────────────

MODELS = ['CenterPoint', 'PETR', 'BEVFusion']
SPLITS = ['day', 'night']

# (badge_text, full_label) for each per-model category
GEN_CAT_LABELS = {
    'good_tp_rich':   ('GOOD', 'High-Recall Samples'),
    'bad_fn_far':     ('BAD',  'Range Failure — Missed at 40–60 m'),
    'bad_fn_sparse':  ('BAD',  'Occlusion Failure — Sparse Objects'),
    'bad_fp_bkg':     ('BAD',  'Background False Positives'),
    'bad_cls_error':  ('BAD',  'Class Confusion'),
    'bad_overall':    ('BAD',  'Worst Overall Performance'),
}

# Work-zone category labels
WZ_CAT_LABELS = {
    'good_tp_rich':   ('GOOD', 'Work Zone — Successful Detection'),
    'bad_fn_far':     ('BAD',  'Work Zone — Distant Object Misses'),
    'bad_fn_sparse':  ('BAD',  'Work Zone — Occlusion Failures'),
    'bad_fp_bkg':     ('BAD',  'Work Zone — False Positives'),
    'bad_cls_error':  ('BAD',  'Work Zone — Class Confusion'),
    'bad_overall':    ('BAD',  'Work Zone — Most Challenging Scenes'),
}

CROSS_CAT_LABELS = {
    'model_diverge': 'Largest Performance Gap Between Models',
    'all_good':      'All Models Succeed',
    'all_bad':       'All Models Fail',
}

WZ_CROSS_CAT_LABELS = {
    'model_diverge': 'Work Zone — Largest Model Disagreement',
    'all_good':      'Work Zone — All Models Succeed',
    'all_bad':       'Work Zone — All Models Fail',
}

MODEL_COLORS = {
    'CenterPoint': '#00BCD4',
    'PETR':        '#FF9800',
    'BEVFusion':   '#E91E63',
}

MAX_PER_CAT_HTML = 5   # thumbnails shown by default per category
PDF_PER_CAT      = 2   # images per category per model in PDF (fits 1 page, nrows=2)

# ─────────────────────────────────────────────────────────────────────────────
# Image discovery
# ─────────────────────────────────────────────────────────────────────────────

def discover_per_model(vis_root: Path, categories: list) -> dict:
    """Walk vis_root/{model}/{split}/{category}/*.png → nested dict."""
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for model in MODELS:
        for split in SPLITS:
            for cat in categories:
                d = vis_root / model / split / cat
                if d.is_dir():
                    result[model][split][cat] = sorted(d.glob('*.png'))
    return result


def discover_cross_model(vis_root: Path, categories: list) -> dict:
    """Walk vis_root/cross_model/{split}/{category}/*.png → nested dict."""
    result = defaultdict(lambda: defaultdict(list))
    for split in SPLITS:
        for cat in categories:
            d = vis_root / 'cross_model' / split / cat
            if d.is_dir():
                result[split][cat] = sorted(d.glob('*.png'))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Stats → HTML table helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cell(v, fmt='.3f', hi=None, lo=None):
    """Coloured <td> for a numeric value."""
    if v is None:
        return '<td>—</td>'
    if hi is not None and lo is not None:
        css = 'g' if v >= hi else ('b' if v <= lo else 'm')
    else:
        css = ''
    s = f'{v:{fmt}}'
    return f'<td class="{css}">{s}</td>' if css else f'<td>{s}</td>'


def aggregate_table(stats: dict, split: str) -> str:
    rows = ['<tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th>'
            '<th>ECE</th><th>TP</th><th>Cls</th><th>Loc</th>'
            '<th>Bkg</th><th>Miss</th></tr>']
    for model in MODELS:
        ms = stats.get(split, {}).get(model)
        if ms is None:
            continue
        agg  = ms.get('aggregate', {})
        tide = ms.get('tide', {}).get('counts', {})
        ece  = ms.get('calibration', {}).get('ece')
        col  = MODEL_COLORS.get(model, '#ccc')
        rows.append(
            f'<tr>'
            f'<td style="color:{col};font-weight:600">{model}</td>'
            + _cell(agg.get('precision'), '.3f', 0.6, 0.4)
            + _cell(agg.get('recall'),    '.3f', 0.6, 0.4)
            + _cell(agg.get('f1'),        '.3f', 0.6, 0.4)
            + _cell(ece, '.3f')
            + f'<td>{tide.get("TP", 0)}</td>'
            + f'<td>{tide.get("Cls", 0)}</td>'
            + f'<td>{tide.get("Loc", 0)}</td>'
            + f'<td>{tide.get("Bkg", 0)}</td>'
            + f'<td>{tide.get("Miss", 0)}</td>'
            + '</tr>'
        )
    return '<table>' + ''.join(rows) + '</table>'


def distance_table(stats: dict, split: str) -> str:
    dist_bins = ['0-20m', '20-40m', '40-60m']
    rows = ['<tr><th>Model</th>' +
            ''.join(f'<th>{b} Recall</th>' for b in dist_bins) + '</tr>']
    for model in MODELS:
        ms = stats.get(split, {}).get(model)
        if ms is None:
            continue
        by_dist = ms.get('by_distance', {})
        col = MODEL_COLORS.get(model, '#ccc')
        cells = ''.join(
            _cell(by_dist.get(b, {}).get('recall'), '.3f', 0.6, 0.3)
            for b in dist_bins
        )
        rows.append(f'<tr><td style="color:{col};font-weight:600">'
                    f'{model}</td>{cells}</tr>')
    return '<table>' + ''.join(rows) + '</table>'


def per_class_table(stats: dict, split: str) -> str:
    all_classes = set()
    for model in MODELS:
        ms = stats.get(split, {}).get(model, {})
        all_classes.update(ms.get('per_class', {}).keys())
    classes = sorted(all_classes)

    avail = [m for m in MODELS if stats.get(split, {}).get(m)]
    rows = ['<tr><th>Class</th>'
            + ''.join(
                '<th colspan="3" style="color:' + MODEL_COLORS.get(m, '#ccc') + ';">'
                + m + '</th>' for m in avail)
            + '</tr>',
            '<tr><th></th>'
            + ''.join('<th>P</th><th>R</th><th>F1</th>' for _ in avail)
            + '</tr>']
    for cls in classes:
        cells = f'<td style="font-style:italic">{cls}</td>'
        for model in MODELS:
            ms = stats.get(split, {}).get(model)
            if ms is None:
                continue
            c = ms.get('per_class', {}).get(cls, {})
            cells += (_cell(c.get('precision'), '.2f', 0.6, 0.4)
                      + _cell(c.get('recall'),    '.2f', 0.6, 0.4)
                      + _cell(c.get('f1'),        '.2f', 0.6, 0.4))
        rows.append(f'<tr>{cells}</tr>')
    return '<table>' + ''.join(rows) + '</table>'


# ─────────────────────────────────────────────────────────────────────────────
# HTML building blocks
# ─────────────────────────────────────────────────────────────────────────────

def _stage_image(src: Path, out_dir: Path) -> str:
    """
    Copy src into docs/img/ (preserving vis/vis_barrier sub-structure)
    and return the path relative to out_dir for use in HTML src= attributes.
    Images already copied are not re-copied.
    """
    # Locate 'vis' or 'vis_barrier' in the path to anchor the sub-structure
    parts = src.parts
    anchor = None
    for i, p in enumerate(parts):
        if p in ('vis', 'vis_barrier'):
            anchor = i
            break
    rel_parts = parts[anchor:] if anchor is not None else parts[-4:]
    dst = out_dir / 'img' / Path(*rel_parts)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
    return str(dst.relative_to(out_dir))


def _img_card(img_path: Path, out_dir: Path, width: int = 340) -> str:
    rel  = _stage_image(img_path, out_dir)
    name = img_path.stem
    return (f'<div class="card" onclick="openModal(\'{rel}\')">'
            f'<img src="{rel}" loading="lazy" width="{width}">'
            f'<div class="cap">{name}</div></div>')


def _section_header(sid: str, badge: str, title: str) -> str:
    badge_cls = 'badge-good' if badge == 'GOOD' else 'badge-bad'
    return (f'<div class="cat-header">'
            f'<span class="badge {badge_cls}">{badge}</span>'
            f'<span class="cat-title">{title}</span></div>')


def build_per_model_section(
        section_id: str,
        heading: str,
        images: dict,           # {model: {split: {cat: [Path]}}}
        cat_labels: dict,       # {cat: (badge, title)}
        out_dir: Path,
        max_imgs: int = MAX_PER_CAT_HTML,
) -> str:
    """
    Renders a full section with model-tabs × split-tabs × category grid.
    """
    avail_models = [m for m in MODELS if any(
        images.get(m, {}).get(s) for s in SPLITS
    )]
    if not avail_models:
        return ''

    # Model tab buttons
    model_tabs = ''.join(
        f'<button class="mtab" data-sid="{section_id}" '
        f'data-model="{m}" style="border-color:{MODEL_COLORS.get(m,"#555")}" '
        f'onclick="switchModel(\'{section_id}\',\'{m}\')">{m}</button>'
        for m in avail_models
    )

    # Per-model content
    model_blocks = ''
    for mi, model in enumerate(avail_models):
        display = 'block' if mi == 0 else 'none'
        col     = MODEL_COLORS.get(model, '#ccc')

        # Split tab buttons
        split_tabs = ''.join(
            f'<button class="stab" data-sid="{section_id}" data-model="{model}" '
            f'data-split="{sp}" '
            f'onclick="switchSplit(\'{section_id}\',\'{model}\',\'{sp}\')">'
            f'{sp.capitalize()}</button>'
            for sp in SPLITS
        )

        # Per-split content
        split_blocks = ''
        for si, split in enumerate(SPLITS):
            sp_display = 'block' if si == 0 else 'none'
            cat_html   = ''
            for cat, (badge, title) in cat_labels.items():
                imgs = images.get(model, {}).get(split, {}).get(cat, [])
                if not imgs:
                    continue
                cards = ''.join(_img_card(p, out_dir) for p in imgs[:max_imgs])
                more  = (f'<p class="more-hint">+{len(imgs)-max_imgs} more</p>'
                         if len(imgs) > max_imgs else '')
                cat_html += (
                    _section_header(f'{section_id}-{model}-{split}-{cat}',
                                    badge, title)
                    + f'<div class="grid">{cards}</div>{more}'
                )
            split_blocks += (
                f'<div id="{section_id}-{model}-{split}" '
                f'class="sp-block" style="display:{sp_display}">'
                + (cat_html or '<p class="empty">No panels generated yet.</p>')
                + '</div>'
            )

        model_blocks += (
            f'<div id="{section_id}-{model}" class="model-block" '
            f'style="display:{display}">'
            f'<div class="split-tabs">{split_tabs}</div>'
            + split_blocks
            + '</div>'
        )

    return (
        f'<section id="{section_id}" class="main-section">'
        f'<h2>{heading}</h2>'
        f'<div class="model-tabs">{model_tabs}</div>'
        + model_blocks
        + '</section>'
    )


def build_cross_model_section(
        section_id: str,
        heading: str,
        images: dict,           # {split: {cat: [Path]}}
        cat_labels: dict,       # {cat: title_str}
        out_dir: Path,
        max_imgs: int = MAX_PER_CAT_HTML,
) -> str:
    avail_splits = [sp for sp in SPLITS if images.get(sp)]
    if not avail_splits:
        return ''

    split_tabs = ''.join(
        f'<button class="stab2" data-sid="{section_id}" data-split="{sp}" '
        f'onclick="switchSplit2(\'{section_id}\',\'{sp}\')">'
        f'{sp.capitalize()}</button>'
        for sp in avail_splits
    )

    split_blocks = ''
    for si, split in enumerate(avail_splits):
        sp_display = 'block' if si == 0 else 'none'
        cat_html = ''
        for cat, title in cat_labels.items():
            imgs = images.get(split, {}).get(cat, [])
            if not imgs:
                continue
            cards = ''.join(_img_card(p, out_dir, width=600) for p in imgs[:max_imgs])
            more  = (f'<p class="more-hint">+{len(imgs)-max_imgs} more</p>'
                     if len(imgs) > max_imgs else '')
            cat_html += (
                f'<div class="cat-header"><span class="cat-title">{title}</span></div>'
                f'<div class="grid">{cards}</div>{more}'
            )
        split_blocks += (
            f'<div id="{section_id}-{split}" class="sp-block" '
            f'style="display:{sp_display}">'
            + (cat_html or '<p class="empty">No panels generated yet.</p>')
            + '</div>'
        )

    return (
        f'<section id="{section_id}" class="main-section">'
        f'<h2>{heading}</h2>'
        f'<div class="split-tabs">{split_tabs}</div>'
        + split_blocks
        + '</section>'
    )


def build_stats_section(stats_gen: dict, stats_wz: dict) -> str:
    """Summary metrics tables for general + work-zone results."""
    if not stats_gen:
        return ''

    blocks = ''
    for split in SPLITS:
        day_night = split.capitalize()
        blocks += f'<div id="stats-{split}" class="sp-block" style="display:{"block" if split=="day" else "none"}">'

        if stats_gen:
            blocks += (
                f'<h3>Overall Performance — {day_night}</h3>'
                + aggregate_table(stats_gen, split)
                + f'<h3>Distance-Stratified Recall — {day_night}</h3>'
                + distance_table(stats_gen, split)
                + f'<h3>Per-Class Breakdown — {day_night}</h3>'
                + per_class_table(stats_gen, split)
            )

        if stats_wz:
            blocks += (
                f'<h3>Work Zone Performance — {day_night}</h3>'
                + aggregate_table(stats_wz, split)
                + f'<h3>Work Zone Distance Recall — {day_night}</h3>'
                + distance_table(stats_wz, split)
            )

        blocks += '</div>'

    split_tabs = ''.join(
        f'<button class="stab2" data-sid="stats" data-split="{sp}" '
        f'onclick="switchSplit2(\'stats\',\'{sp}\')">{sp.capitalize()}</button>'
        for sp in SPLITS
    )
    return (
        '<section id="metrics" class="main-section">'
        '<h2>Quantitative Results</h2>'
        f'<div class="split-tabs">{split_tabs}</div>'
        + blocks
        + '</section>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# Full HTML assembly
# ─────────────────────────────────────────────────────────────────────────────

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d0d0d; color: #ccc; font-family: 'Segoe UI', Arial, sans-serif;
       display: flex; min-height: 100vh; font-size: 13px; }

/* ── Sidebar ── */
#sidebar { width: 230px; min-height: 100vh; background: #141414;
           padding: 20px 14px; position: sticky; top: 0; overflow-y: auto;
           border-right: 1px solid #222; flex-shrink: 0; }
#sidebar h1 { font-size: 13px; color: #fff; margin-bottom: 20px;
              line-height: 1.4; letter-spacing: .3px; }
#sidebar .nav-group { margin-bottom: 20px; }
#sidebar .nav-group-title { font-size: 10px; text-transform: uppercase;
                             color: #555; letter-spacing: 1px; margin-bottom: 6px; }
#sidebar a { display: block; color: #888; text-decoration: none; padding: 4px 8px;
             border-radius: 4px; font-size: 12px; margin: 1px 0; }
#sidebar a:hover { background: #222; color: #eee; }

/* ── Main ── */
#main { flex: 1; padding: 36px 44px; max-width: 1600px; }

.main-section { margin-bottom: 64px; }
.main-section h2 { font-size: 18px; color: #eee; border-bottom: 1px solid #2a2a2a;
                   padding-bottom: 10px; margin-bottom: 16px; }
h3 { font-size: 13px; color: #aaa; margin: 20px 0 8px; text-transform: uppercase;
     letter-spacing: .5px; }

/* ── Tabs ── */
.model-tabs, .split-tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
.mtab { background: #1a1a1a; border: 1px solid #444; color: #aaa;
        padding: 5px 14px; border-radius: 20px; cursor: pointer; font-size: 12px;
        transition: background .15s; }
.mtab.active, .mtab:hover { background: #2a2a2a; color: #fff; }
.stab, .stab2 { background: #1a1a1a; border: 1px solid #333; color: #888;
                padding: 4px 12px; border-radius: 4px; cursor: pointer; font-size: 11px; }
.stab.active, .stab2.active, .stab:hover, .stab2:hover { background: #333; color: #fff; }

/* ── Category header ── */
.cat-header { display: flex; align-items: center; gap: 10px; margin: 22px 0 8px; }
.badge { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 3px;
         letter-spacing: .6px; }
.badge-good { background: #003320; color: #00E676; }
.badge-bad  { background: #2d0000; color: #FF1744; }
.cat-title  { font-size: 14px; color: #ddd; }
.more-hint  { font-size: 11px; color: #555; margin: 4px 0 12px; }
.empty      { color: #444; font-size: 12px; padding: 12px 0; }

/* ── Image grid ── */
.grid { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 4px; }
.card { background: #181818; border: 1px solid #252525; border-radius: 6px;
        overflow: hidden; cursor: pointer; transition: border-color .15s; }
.card:hover { border-color: #555; }
.card img   { display: block; height: auto; }
.card .cap  { padding: 4px 8px; font-size: 10px; color: #666; }

/* ── Stats tables ── */
table  { border-collapse: collapse; font-size: 12px; margin-bottom: 16px; }
th     { background: #1e1e1e; color: #888; padding: 6px 12px;
         text-align: left; border: 1px solid #2a2a2a; white-space: nowrap; }
td     { padding: 5px 12px; border: 1px solid #222; }
tr:nth-child(even) td { background: #131313; }
.g { color: #00E676; }
.b { color: #FF5252; }
.m { color: #FFEA00; }

/* ── Lightbox ── */
#lb { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.93);
      z-index: 9999; justify-content: center; align-items: center; }
#lb.on { display: flex; }
#lb img { max-width: 95vw; max-height: 95vh; border-radius: 4px; }
#lb-x   { position: absolute; top: 14px; right: 22px; color: #888;
           font-size: 28px; cursor: pointer; line-height: 1; }
#lb-x:hover { color: #fff; }
"""

JS = """
// ── Lightbox ──────────────────────────────────────────────────────────────
function openModal(src) {
  document.getElementById('lb-img').src = src;
  document.getElementById('lb').classList.add('on');
}
function closeLb() { document.getElementById('lb').classList.remove('on'); }
document.getElementById('lb').addEventListener('click', e => {
  if (e.target === e.currentTarget) closeLb();
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeLb(); });

// ── Model tabs ────────────────────────────────────────────────────────────
function switchModel(sid, model) {
  document.querySelectorAll(`.mtab[data-sid="${sid}"]`).forEach(b => {
    b.classList.toggle('active', b.dataset.model === model);
  });
  document.querySelectorAll(`.model-block[id^="${sid}-"]`).forEach(d => {
    d.style.display = d.id === `${sid}-${model}` ? 'block' : 'none';
  });
}

// ── Split tabs (per model) ─────────────────────────────────────────────────
function switchSplit(sid, model, split) {
  document.querySelectorAll(`.stab[data-sid="${sid}"][data-model="${model}"]`).forEach(b => {
    b.classList.toggle('active', b.dataset.split === split);
  });
  document.querySelectorAll(`.sp-block[id^="${sid}-${model}-"]`).forEach(d => {
    d.style.display = d.id === `${sid}-${model}-${split}` ? 'block' : 'none';
  });
}

// ── Split tabs (comparison / stats) ───────────────────────────────────────
function switchSplit2(sid, split) {
  document.querySelectorAll(`.stab2[data-sid="${sid}"]`).forEach(b => {
    b.classList.toggle('active', b.dataset.split === split);
  });
  document.querySelectorAll(`.sp-block[id^="${sid}-"]`).forEach(d => {
    const target = `${sid}-${split}`;
    if (d.id === target || d.id.startsWith(target + '-')) return;
    d.style.display = 'none';
  });
  const show = document.getElementById(`${sid}-${split}`);
  if (show) show.style.display = 'block';
}

// Activate first tab buttons on load
window.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.mtab').forEach(b => {
    const sid = b.dataset.sid;
    const first = document.querySelector(`.mtab[data-sid="${sid}"]`);
    if (first && !document.querySelector(`.mtab[data-sid="${sid}"].active`))
      first.classList.add('active');
  });
  document.querySelectorAll('.stab').forEach(b => {
    const { sid, model } = b.dataset;
    const sel = `.stab[data-sid="${sid}"][data-model="${model}"]`;
    const first = document.querySelector(sel);
    if (first && !document.querySelector(sel + '.active'))
      first.classList.add('active');
  });
  document.querySelectorAll('.stab2').forEach(b => {
    const first = document.querySelector(`.stab2[data-sid="${b.dataset.sid}"]`);
    if (first && !document.querySelector(`.stab2[data-sid="${b.dataset.sid}"].active`))
      first.classList.add('active');
  });
});
"""


def build_sidebar(has_wz: bool, has_cross: bool, has_cross_wz: bool) -> str:
    links = [
        ('General Detection', [
            ('#metrics',      'Quantitative Results'),
            ('#gen-det',      'Detection Examples'),
            ('#gen-cross',    'Cross-Model Comparison') if has_cross else None,
        ]),
    ]
    if has_wz:
        links.append(('Work Zone Behaviour', [
            ('#wz-det',       'Work Zone Examples'),
            ('#wz-cross',     'Work Zone Model Comparison') if has_cross_wz else None,
        ]))

    html = ''
    for group_title, items in links:
        html += f'<div class="nav-group"><div class="nav-group-title">{group_title}</div>'
        for item in items:
            if item:
                html += f'<a href="{item[0]}">{item[1]}</a>'
        html += '</div>'
    return html


def generate_html(
        stats_gen: dict,
        stats_wz:  dict,
        imgs_gen:  dict,
        imgs_wz:   dict,
        imgs_cross:    dict,
        imgs_cross_wz: dict,
        out_dir: Path,
        title: str = 'WorkIng Benchmark — Detection Supplemental',
) -> str:

    has_wz       = bool(stats_wz and any(imgs_wz.values()))
    has_cross    = bool(any(imgs_cross.values()))
    has_cross_wz = bool(has_wz and any(imgs_cross_wz.values()))

    sidebar_html = build_sidebar(has_wz, has_cross, has_cross_wz)
    stats_html   = build_stats_section(stats_gen, stats_wz if has_wz else None)

    gen_det_html = build_per_model_section(
        'gen-det', 'Detection Examples', imgs_gen, GEN_CAT_LABELS, out_dir
    )
    gen_cross_html = build_cross_model_section(
        'gen-cross', 'Cross-Model Comparison', imgs_cross, CROSS_CAT_LABELS, out_dir
    ) if has_cross else ''

    wz_det_html = build_per_model_section(
        'wz-det', 'Work Zone Behaviour — Detection Examples',
        imgs_wz, WZ_CAT_LABELS, out_dir
    ) if has_wz else ''
    wz_cross_html = build_cross_model_section(
        'wz-cross', 'Work Zone Behaviour — Cross-Model Comparison',
        imgs_cross_wz, WZ_CROSS_CAT_LABELS, out_dir
    ) if has_cross_wz else ''

    wz_divider = (
        '<section class="main-section">'
        '<h2 style="color:#FF9800;border-color:#3a2a00">'
        '&#9888;&#xFE0E; Work Zone Behaviour Analysis</h2>'
        '<p style="color:#888;font-size:12px;margin-top:8px">'
        'Results computed on scenes recorded in active construction and work zones. '
        'All models are evaluated under the same benchmark protocol; '
        'the work zone subset represents a particularly challenging operational domain.'
        '</p></section>'
    ) if has_wz else ''

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>

<nav id="sidebar">
  <h1>WorkIng Benchmark<br>Detection Supplemental</h1>
  {sidebar_html}
</nav>

<main id="main">

  <div class="main-section" style="margin-bottom:32px">
    <h2 style="font-size:22px">{title}</h2>
    <p style="color:#666;margin-top:8px;font-size:12px">
      Supplemental visualizations for the W+D+C benchmark configuration.
      Each panel shows a Bird's-Eye View (left) and six camera projections (right).
      Colours: <span style="color:#00E676">&#9646; TP</span>
               <span style="color:#FF1744">&#9646; Missed GT (FN)</span>
               <span style="color:#FF6D00">&#9646; Bkg FP</span>
               <span style="color:#E040FB">&#9646; Cls error</span>
               <span style="color:#FFEA00">&#9646; Loc error</span>
    </p>
  </div>

  {stats_html}
  {gen_det_html}
  {gen_cross_html}
  {wz_divider}
  {wz_det_html}
  {wz_cross_html}

</main>

<div id="lb" onclick="">
  <span id="lb-x" onclick="closeLb()">&#x2715;</span>
  <img id="lb-img" src="">
</div>

<script>{JS}</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# PDF generation
# ─────────────────────────────────────────────────────────────────────────────

_PDF_DPI    = 72     # screen-quality; text ≈8 px (zoom 1.5× to read comfortably)
_CELL_W     = 13     # inches per column
_CELL_H     = 6.5    # inches per row  (works for both 2.16:1 general and 1.32:1 cross-model)
_MAX_IMG_PX = 950    # resize source to match 72dpi × _CELL_W ≈ 936 px; avoids wasted data


def _load_img(path: Path):
    """Load and downsample image so embedded pixels match the PDF canvas size."""
    try:
        from PIL import Image as PILImage
        img = PILImage.open(path).convert('RGB')
        if img.width > _MAX_IMG_PX:
            h = int(img.height * _MAX_IMG_PX / img.width)
            img = img.resize((_MAX_IMG_PX, h), PILImage.LANCZOS)
        return np.array(img)
    except Exception:
        return None


def _pdf_page(pdf: PdfPages, images: list, page_title: str,
              ncols: int = 1, nrows: int = 2):
    """Write one or more PDF pages (auto-paginated).

    Images are pre-downsampled to _MAX_IMG_PX wide before embedding so that the
    PDF cell dimensions (_CELL_W × _CELL_H in) match the pixel budget and the
    page weight stays small (~300–500 KB/page at _PDF_DPI=100).
    """
    slots = ncols * nrows
    batches = [images[i:i + slots] for i in range(0, len(images), slots)]
    if not batches:
        return

    n_pages = len(batches)
    for page_idx, batch in enumerate(batches):
        loaded = [_load_img(p) for p in batch]
        if not any(x is not None for x in loaded):
            continue

        actual_rows = max(1, math.ceil(len(batch) / ncols))
        pad = [None] * (actual_rows * ncols - len(loaded))
        page_suffix = f'  ({page_idx + 1} / {n_pages})' if n_pages > 1 else ''

        fig, axes = plt.subplots(actual_rows, ncols,
                                 figsize=(ncols * _CELL_W, actual_rows * _CELL_H + 0.9),
                                 facecolor='#0d0d0d', squeeze=False)
        axes = np.array(axes).flatten()

        fig.suptitle(page_title + page_suffix, color='white', fontsize=15,
                     y=0.998, fontweight='bold')

        for ax, img in zip(axes, loaded + pad):
            ax.set_facecolor('#0d0d0d')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor('#444')
            if img is not None:
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, '—', transform=ax.transAxes,
                        color='#444', ha='center', va='center', fontsize=18)

        plt.tight_layout(rect=[0, 0, 1, 0.988])
        pdf.savefig(fig, facecolor='#0d0d0d', dpi=_PDF_DPI)
        plt.close(fig)


def _dedup(paths: list, seen: set) -> list:
    """Filter out paths whose token (filename stem after first '_') is already in seen."""
    out = []
    for p in paths:
        token = p.stem.split('_', 1)[-1]
        if token not in seen:
            seen.add(token)
            out.append(p)
    return out


def generate_pdf(
        imgs_gen:      dict,
        imgs_wz:       dict,
        imgs_cross:    dict,
        imgs_cross_wz: dict,
        out_path: Path,
        n: int = PDF_PER_CAT,
):
    """PDF contains Work Zone analysis only.

    Layout: 2 images per page per split.  A per-model seen-set prevents the same
    scene token appearing across multiple categories.
    """
    with PdfPages(out_path) as pdf:

        # Cover page
        fig = plt.figure(figsize=(11, 7), facecolor='#0d0d0d')
        fig.text(0.5, 0.60, 'WorkIng Benchmark', color='white',
                 fontsize=24, ha='center', fontweight='bold')
        fig.text(0.5, 0.50, 'Work Zone Behaviour Analysis — Supplemental Material',
                 color='#888', fontsize=14, ha='center')
        fig.text(0.5, 0.38,
                 'Results computed on scenes recorded in active construction and work zones.',
                 color='#555', fontsize=10, ha='center')
        pdf.savefig(fig, facecolor='#0d0d0d')
        plt.close(fig)

        # Work zone per-model, per-split, per-category.
        # seen_model tracks tokens already used within this model to avoid duplicates.
        for model in MODELS:
            seen_model: set = set()
            for split in SPLITS:
                for cat, (badge, title) in WZ_CAT_LABELS.items():
                    candidates = imgs_wz.get(model, {}).get(split, {}).get(cat, [])
                    fresh = _dedup(candidates, seen_model)[:n]
                    if not fresh:
                        continue
                    _pdf_page(pdf, fresh,
                              f'[{badge}] {title}  |  {model}  |  {split.capitalize()}')

        # Work zone cross-model (1 image per split per category)
        for cat, title in WZ_CROSS_CAT_LABELS.items():
            for split in SPLITS:
                imgs = imgs_cross_wz.get(split, {}).get(cat, [])
                if not imgs:
                    continue
                _pdf_page(pdf, imgs[:1],
                          f'{title}  |  {split.capitalize()}',
                          ncols=1, nrows=1)

    print(f'PDF saved: {out_path}')


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    repo = Path(__file__).parent.parent.parent   # WorkIng/
    default_root = repo / 'WorkIng_perception' / 'work_dirs' / 'case_analysis'
    p = argparse.ArgumentParser()
    p.add_argument('--results-root', type=Path, default=default_root)
    p.add_argument('--out-dir',      type=Path, default=repo / 'docs')
    p.add_argument('--title',        default='WorkIng Benchmark — Detection Supplemental')
    p.add_argument('--max-per-cat',  type=int, default=MAX_PER_CAT_HTML)
    p.add_argument('--pdf-per-cat',  type=int, default=PDF_PER_CAT)
    p.add_argument('--no-pdf',       action='store_true')
    return p.parse_args()


def _load_stats(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    print(f'  [warn] stats not found: {path}')
    return {}


def main():
    args = parse_args()
    root     = args.results_root
    out_dir  = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'Results root : {root}')
    print(f'Output dir   : {out_dir}')

    # Load stats
    stats_gen = _load_stats(root / 'sample_stats.json')
    stats_wz  = _load_stats(root / 'sample_stats_barrier.json')

    # Discover images
    vis_gen = root / 'vis'
    vis_wz  = root / 'vis_barrier'

    gen_cats  = list(GEN_CAT_LABELS.keys())
    cross_cats = list(CROSS_CAT_LABELS.keys())

    imgs_gen      = discover_per_model(vis_gen, gen_cats)
    imgs_wz       = discover_per_model(vis_wz,  gen_cats)  # same category keys
    imgs_cross    = discover_cross_model(vis_gen, cross_cats)
    imgs_cross_wz = discover_cross_model(vis_wz,  cross_cats)

    # HTML
    html_path = out_dir / 'supplemental.html'
    html = generate_html(
        stats_gen, stats_wz,
        imgs_gen,  imgs_wz,
        imgs_cross, imgs_cross_wz,
        out_dir,
        title=args.title,
    )
    html_path.write_text(html, encoding='utf-8')
    print(f'HTML saved   : {html_path}')

    # Report copied images
    img_dir = out_dir / 'img'
    if img_dir.exists():
        n_imgs  = sum(1 for _ in img_dir.rglob('*.png'))
        size_mb = sum(f.stat().st_size for f in img_dir.rglob('*.png')) / 1e6
        print(f'Images copied: {n_imgs} PNGs → docs/img/  ({size_mb:.0f} MB)')
        print(f'  Add to .gitignore if large:  docs/img/')

    # PDF
    if not args.no_pdf:
        pdf_path = out_dir / 'supplemental.pdf'
        generate_pdf(
            imgs_gen, imgs_wz, imgs_cross, imgs_cross_wz,
            pdf_path, n=args.pdf_per_cat
        )


if __name__ == '__main__':
    main()
