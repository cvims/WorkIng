# WorkIng-CARLA → COCO 2D instance annotations

Converts WorkIng-CARLA recordings into COCO-format 2D instance-segmentation
annotations. These are used for the sim2real experiment: train Mask R-CNN /
Mask DINO on WorkIng-CARLA and evaluate them on real images from the
[ROADWork dataset](https://github.com/anuragxel/roadwork-dataset).

## How masks are generated

For each annotated object (from `anno/*.json.gz`) and each of the six cameras:

1. The object's 3D box (`world_cord`) is projected into the camera, using the
   same convention as `WorkIng_CARLA/team_code/utils.py:get_image_point`.
2. **raw mode:** the instance-segmentation PNG saved by the data-collection
   agent (R = semantic tag, G+B = per-actor id) is matched to the object by a
   majority vote of the mask pixels inside the projected hull. The matched
   per-pixel mask is stored as the polygon.
3. A quality check compares the matched mask area with the projected-hull area:
   - mask much smaller than expected → object is mostly occluded → **dropped**
   - mask in the normal range → **mask kept**
   - mask much larger than expected → matched a different object → **falls
     back to the projected 3D-box hull**
4. **roadwork mode:** only work-zone furniture and signs are exported. They are
   remapped to ROADWork's 17 base categories through `class_mapping.py`, and
   touching instances of the same category are merged (e.g. a row of barriers).

## Files

| File | Purpose |
|------|---------|
| `carla_to_coco.py` | Converter (`--categories raw` or `roadwork`) and QA overlay (`--visualize 2d/3d`) |
| `class_mapping.py` | WorkIng-CARLA asset name → ROADWork category. Run `python class_mapping.py` for a self-check over all assets |
| `visualize_coco.py` | Stand-alone QA overlay of the stored 2D annotations or 3D boxes |
| `validate_semantic_tags.py` | Diagnostic: samples semantic-tag colours at projected object centres |

## Usage

Run the commands from this directory (`dataset_scripts/data_conversion/segmentation/`).

```bash
# 1. QA overlay for one frame (written to qa_overlays/)
python visualize_coco.py $CARLA_DATASET_ROOT/data/<route>/<scenario> \
    --mode 2d --frame 1 --cam CAM_FRONT_LEFT

# 2a. Sim2real: ROADWork taxonomy, one merged COCO file
python carla_to_coco.py $CARLA_DATASET_ROOT/data/<route>/<scenario_1> ... \
    --categories roadwork --out instances_workingcarla_train.json \
    --downsample-step 1 --workers 16

# 2b. All objects with their own CARLA type_id, one COCO file per camera
python carla_to_coco.py $CARLA_DATASET_ROOT/data/<route>/<scenario_1> ... \
    --categories raw --out-dir coco2d/ --workers 16
```

The `roadwork` output uses ROADWork's exact `categories` (same ids and names).
Checkpoints trained on it can therefore be evaluated directly on ROADWork's
real annotations (`$ROADWORK_ROOT/annotations/instances_*_gps_split.json`)
without any label remapping. See
[docs/TRAIN_EVAL.md](../../../docs/TRAIN_EVAL.md#part-3--sim2real-2d-instance-segmentation)
for training and evaluation.
