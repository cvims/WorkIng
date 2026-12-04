# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

"""
WorkIng-CARLA -> ROADWork class mapping.

Ground truth for ROADWork's category list was pulled directly from the downloaded
COCO annotation file (not from the paper/README, which round the count to "15"):

    $ROADWORK_ROOT/annotations/instances_train_gps_split.json  -> 17 base categories
    $ROADWORK_ROOT/annotations/instances_train_gps_split_with_signs.json -> +32 fine-grained sign-graphic subtypes

WorkIng-CARLA's raw per-object class comes from `bbox["type_id"]` in the per-frame
annotation JSON (anno/*.json.gz) -- the literal CARLA blueprint path, e.g.
"static.prop.cone.traffic_cone_001_traffic_cone_001". This is NOT the same as the
semantic-segmentation pixel mask's class -- see segmentation/README.md for why the
mask can't be trusted for class discrimination and shouldn't be used for it.

Mapping confidence, by source:
  HIGH   -- asset is explicitly assigned to a named role ("cone" / "barrier") in
            road_wz_config.py's per-region trafficsign_set. This is the project's
            own authoritative role assignment, not a guess from the blueprint name.
  MEDIUM -- asset only appears in name_mapping.py's flat catalog (currently all
            collapsed to one 'traffic_cone' bucket there); classified here by
            keyword pattern on the blueprint name.
  REVIEW -- naming is ambiguous or the asset's real-world appearance can't be
            inferred from its blueprint name alone. Flagged explicitly; confirm
            visually before trusting the mapping for these.

Extend WORKING_TO_ROADWORK / FINE_CLASS_ROADWORK_CATEGORY as new assets are added
to road_wz_config.py or name_mapping.py -- this file will fall out of sync with
those otherwise.
"""
from __future__ import annotations

# ─── ROADWork's exact category list (base, no sign-graphic subtypes) ──────────
# id : name, taken verbatim from instances_train_gps_split.json "categories".
ROADWORK_CATEGORIES = [
    {"id": 1,  "name": "Police Officer"},
    {"id": 2,  "name": "Police Vehicle"},
    {"id": 3,  "name": "Cone"},
    {"id": 4,  "name": "Fence"},
    {"id": 5,  "name": "Drum"},
    {"id": 6,  "name": "Barricade"},
    {"id": 7,  "name": "Barrier"},
    {"id": 8,  "name": "Work Vehicle"},
    {"id": 9,  "name": "Vertical Panel"},
    {"id": 10, "name": "Tubular Marker"},
    {"id": 11, "name": "Arrow Board"},
    {"id": 12, "name": "Bike Lane"},
    {"id": 13, "name": "Work Equipment"},
    {"id": 14, "name": "Worker"},
    {"id": 15, "name": "Other Roadwork Objects"},
    {"id": 16, "name": "Temporary Traffic Control Message Board"},
    {"id": 17, "name": "Temporary Traffic Control Sign"},
]
ROADWORK_NAME_TO_ID = {c["name"]: c["id"] for c in ROADWORK_CATEGORIES}


# ─── Tier 1 (HIGH confidence): road_wz_config.py's explicit role assets ───────
# Copied from WorkIng_CARLA/scenario_runner_autopilot/srunner/scenarios/road_wz_config.py
# trafficsign_set[region]['cone'] / trafficsign_set[region]['barrier'] across all
# six regions. These are the assets actually placed by the scenario generator,
# so they cover the bulk of instances even though the full catalog (Tier 2) is
# much larger.
ROLE_ASSET_TO_ROADWORK = {
    # cone role across regions
    "warningreflectolight":            "Tubular Marker",  # post-mounted reflector/light, not cone-shaped -- REVIEW
    "warningreflectolight_blackred":   "Tubular Marker",  # REVIEW
    "warningreflectolight_blackred_2": "Tubular Marker",  # REVIEW
    "construction-assets1_drum1":      "Drum",            # literally a drum mesh, used in the "cone" role slot
    # barrier role across regions
    "barrierfencemergewithlight":      "Barrier",
    "barrierfencewithlight_yellowred": "Barrier",
    "streetbarrier":                   "Barrier",
}

# ─── Tier 2 (MEDIUM confidence): keyword rules over name_mapping.py's catalog ─
# Applied to the CARLA blueprint path (bbox["type_id"]) in order; first match wins.
# name_mapping.py currently collapses ALL of these to one 'traffic_cone' class --
# this table re-derives a finer split directly from the blueprint name instead of
# relying on that already-collapsed intermediate class.
KEYWORD_RULES = [
    # (substring to match in type_id, ROADWork category)
    ("wood_road_block",   "Barricade"),        # e.g. static.prop.barrier.small.wood_road_block_*
    ("chipped_road_block","Barricade"),
    ("road_block",         "Barricade"),        # static.prop.block.road_block_*
    ("concrete_barrier",   "Barrier"),
    ("crush_barrier",      "Barrier"),
    ("barrierfence",        "Barrier"),          # any other barrierfence* variant not in Tier 1
    ("barrier",             "Barrier"),          # catch-all barrier.* fallback
    ("block",                "Barricade"),        # catch-all block.* fallback
    ("traffic_cone",         "Cone"),
    ("constructioncone",     "Cone"),
    ("trafficcone",          "Cone"),
    ("warningreflector",     "Tubular Marker"),   # REVIEW -- see Tier 1 note, same device family
    ("warningconstruction",  "Temporary Traffic Control Sign"),  # the diamond "CONSTRUCTION AHEAD" road sign, not a cone
    ("warningaccident",      "Cone"),             # REVIEW
    ("trafficwarning",       "Cone"),             # REVIEW
    ("cone",                  "Cone"),             # catch-all cone.* fallback
]

# ─── Sign / debris / misc (already clean 1:1 in name_mapping.py) ─────────────
# All static.prop.merge.*, arrow*, bend.*, trafficsign.*, speedlimit.* -> 'traffic_sign'
# in name_mapping.py already. ROADWork keeps a single "Temporary Traffic Control Sign"
# base category (id 17) with 32 additional graphic-subtype categories in the
# _with_signs.json split -- use the base category unless/until per-graphic
# annotation is worth the extra effort.
TRAFFIC_SIGN_ROADWORK_CATEGORY = "Temporary Traffic Control Sign"

# static.prop.dirtdebris01/02 -> currently 'others' in name_mapping.py.
# ROADWork has no debris class; closest is the catch-all.
DEBRIS_ROADWORK_CATEGORY = "Other Roadwork Objects"

# static.prop.pole.roadsigns01 -> currently 'others' in name_mapping.py, despite
# the name suggesting it's sign-related. Flagged -- decide sign vs debris.
REVIEW_ASSETS = {
    "static.prop.pole.roadsigns01": "unclear whether this should route to "
                                     "Temporary Traffic Control Sign or stay Other",
}


def _asset_key(type_id: str) -> str:
    """Extract the trailing asset name from a CARLA blueprint path, e.g.
    'static.prop.cone.traffic_cone_001_traffic_cone_001' -> the part after
    'static.prop.<category>.'. Falls back to the full string if unexpected."""
    parts = type_id.split(".")
    if len(parts) >= 4 and parts[0] == "static" and parts[1] == "prop":
        return ".".join(parts[3:]) or parts[2]
    return type_id


def type_id_to_roadwork_category(type_id: str) -> str | None:
    """
    Map a raw CARLA blueprint path (bbox['type_id']) to a ROADWork category name.
    Returns None for classes this mapping intentionally doesn't cover (vehicles,
    pedestrians, traffic lights -- handled by the existing NameMapping pipeline,
    not this one, which is scoped to work-zone furniture + signs).
    """
    if "trafficsign" in type_id or any(
        type_id.startswith(f"static.prop.{p}") for p in ("merge.", "arrow", "bend.", "speedlimit")
    ):
        return TRAFFIC_SIGN_ROADWORK_CATEGORY

    if "dirtdebris" in type_id:
        return DEBRIS_ROADWORK_CATEGORY

    if type_id in REVIEW_ASSETS:
        return None  # deliberately unmapped -- see REVIEW_ASSETS

    asset_key = _asset_key(type_id)
    if asset_key in ROLE_ASSET_TO_ROADWORK:
        return ROLE_ASSET_TO_ROADWORK[asset_key]

    for keyword, category in KEYWORD_RULES:
        if keyword in type_id:
            return category

    return None  # not a work-zone furniture/sign asset (vehicle, pedestrian, etc.)


if __name__ == "__main__":
    # Quick self-check: run against every asset name currently in name_mapping.py
    # and report anything that falls through unmapped, so gaps are visible before
    # a real conversion run.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "carla_conversion"))
    from name_mapping import NameMapping  # noqa: E402

    unmapped = []
    for type_id, coarse_cls in NameMapping.items():
        if coarse_cls != "traffic_cone":
            continue  # only auditing the collapsed work-zone-furniture bucket
        result = type_id_to_roadwork_category(type_id)
        if result is None:
            unmapped.append(type_id)

    print(f"{len(NameMapping)} total assets in name_mapping.py")
    if unmapped:
        print(f"{len(unmapped)} 'traffic_cone'-bucket assets did NOT resolve to a ROADWork category:")
        for t in unmapped:
            print(f"  - {t}")
    else:
        print("All 'traffic_cone'-bucket assets resolved to a ROADWork category.")
