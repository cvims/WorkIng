"""Convert a checkpoint saved under spconv v1 to spconv v2 weight layout.

spconv v1 stores sparse conv weights as [out, kD, kH, kW, in].
spconv v2 stores sparse conv weights as [kD, kH, kW, in, out].

Also handles BEVFusion-specific issues:
  - Drops view_transform.frustum (a precomputed buffer that is re-initialized
    from the current config, so a stale one from the checkpoint causes a shape
    mismatch when the feature_size/image_size differs between runs).

Usage:
    python tools/model_converters/convert_spconv_v1_to_v2.py \
        <src_checkpoint.pth> <dst_checkpoint.pth>
"""
import argparse
import torch

# Buffers that are purely derived from config and must be re-created by the
# model at init time.  Loading a stale copy from a checkpoint causes shape
# mismatches when any geometry parameter (feature_size, dbound, …) changed.
_CONFIG_DERIVED_BUFFERS = {
    'view_transform.frustum',
}


def convert(src: str, dst: str) -> None:
    checkpoint = torch.load(src, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)

    converted = {}
    for key, weight in state_dict.items():
        if key in _CONFIG_DERIVED_BUFFERS:
            print(f'  dropped config-derived buffer: {key} {list(weight.shape)}')
            continue
        if weight.dim() == 5:
            old_shape = list(weight.shape)
            # Detect spconv v1 layout: [out, kD, kH, kW, in].
            # In v1 the kernel dims are at indices 1-3; in v2 they are at 0-2.
            # Heuristic: if shape[0] > shape[4] it is very likely v1 layout
            # (out_channels tends to be larger than in_channels, or equal).
            # We always permute here because this script is only called for v1
            # checkpoints.
            weight = weight.permute(1, 2, 3, 4, 0).contiguous()
            print(f'  converted {key}: {old_shape} -> {list(weight.shape)}')
        converted[key] = weight

    if 'state_dict' in checkpoint:
        checkpoint['state_dict'] = converted
    else:
        checkpoint = converted

    torch.save(checkpoint, dst)
    print(f'Saved converted checkpoint to {dst}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('src', help='source checkpoint (spconv v1)')
    parser.add_argument('dst', help='destination checkpoint (spconv v2)')
    args = parser.parse_args()
    convert(args.src, args.dst)
