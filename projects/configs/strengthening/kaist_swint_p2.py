"""Swin-T VFNet + P2 on kaist: kaist_swint.py plus exactly the P2 changes of ../thermal_benchmark/kaist_p2.py."""
_base_ = './kaist_swint.py'
model = dict(
    backbone=dict(out_indices=(0, 1, 2, 3)),
    neck=dict(in_channels=[96, 192, 384, 768], start_level=0, num_outs=6),
    bbox_head=dict(
        strides=[4, 8, 16, 32, 64, 128],
        regress_ranges=((-1, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1e8)),
        anchor_generator=dict(type='AnchorGenerator', ratios=[1.0], octave_base_scale=8,
                              scales_per_octave=1, center_offset=0.0,
                              strides=[4, 8, 16, 32, 64, 128])))
