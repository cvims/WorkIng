# Copyright (c) 2026 Computer Vision for Intelligent Mobility Systems.
# SPDX-License-Identifier: MIT

trafficsign_set = {
    "eu":{
        "speedlimiter": "wc",
        "arrow": "yrl",
        "merge": "yt",
        "bend": "yd",
        "arrowlr": "bc",
        "cone": "warningreflectolight",
        "barrier": "barrierfencemergewithlight",
        "lanemarking": "yellow2",
        "floorsign": "yellow"  
    },
    "dach":{
        "speedlimiter": "wc",
        "arrow": "yrl",
        "merge": "wt",
        "bend": "yd",
        "arrowlr": "bc",
        "cone": "warningreflectolight",
        "barrier": "barrierfencemergewithlight",
        "lanemarking": "yellow2",
        "floorsign": "yellow"  
    },
    "nordic":{
        "speedlimiter": "yc",
        "arrow": "yrl",
        "merge": "yt",
        "bend": "yd",
        "arrowlr": "bc",
        "cone": "warningreflectolight_blackred",
        "barrier": "streetbarrier",
        "lanemarking": "yellow2",
        "floorsign": "yellow"  
    },
    "china":{
        "speedlimiter": "wc",
        "arrow": "yrl",
        "merge": "yt",
        "bend": "yd",
        "arrowlr": "bc",
        "cone": "warningreflectolight_blackred_2",
        "barrier": "barrierfencewithlight_yellowred",
        "lanemarking": "yellow2",
        "floorsign": "yellow"  
    },
    "australia":{
        "speedlimiter": "bwc",
        "arrow": "yd",
        "merge": "yd",
        "bend": "yd",
        "arrowlr": "wr",
        "cone": "construction-assets1_drum1",
        "barrier": "streetbarrier",
        "lanemarking": "yellow2",
        "floorsign": "yellow"
    },
    "us": {
        "speedlimiter": "wr",
        "arrow": "yd",
        "merge": "yd",
        "bend": "yd",
        "arrowlr": "wr",
        "cone": "construction-assets1_drum1",
        "barrier": "streetbarrier",
        "lanemarking": "yellow2",
        "floorsign": "yellow"
    }
}
speedlimiter_set = {"30", "40", "50", "60", "70", "80", "90", "100", "110", "120"}
prop_class_set = {"cone", "barrier"}
prop_yaw_offset = {
    "static.prop.merge.yt.r": 180,
    "static.prop.merge.yt.l": 180,
    "static.prop.speedlimit.yc.30": 180,
    "static.prop.speedlimit.yc.40": 180,
    "static.prop.speedlimit.yc.50": 180,
    "static.prop.speedlimit.yc.60": 180,
    "static.prop.speedlimit.yc.70": 180,
    "static.prop.speedlimit.yc.80": 180,
    "static.prop.speedlimit.yc.90": 180,
    "static.prop.speedlimit.yc.100": 180,
    "static.prop.speedlimit.yc.110": 180,
    "static.prop.speedlimit.yc.120": 180,
    "static.prop.barrier.large.barrier_003_cgaxis_models_113_40_01": 90,
    "static.prop.barrier.barrierfencemergewithlight": 90,
    "static.prop.barrier.barrierfencewithlight_yellowred": 90,
    "static.prop.barrier.barrierfencewithlight_yellow": 90,
    "static.prop.barrier.barrierfencemerge": 90,
}
walker_type = list(range(0, 10)) + list(range(15, 46))