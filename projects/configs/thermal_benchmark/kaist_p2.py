"""Generic small-object reference: add P2 (stride 4) to the kaist baseline.

FPN starts at C2 with 6 outputs (P2-P7); head/ATSS anchor strides and
regress ranges extended by one level. P3-P7 reg_denoms (64..1024) are unchanged.
Not a contribution: separates "more resolution" from the contrast module.
"""
_base_ = './kaist_baseline.py'
model = dict(
    neck=dict(start_level=0, num_outs=6),
    bbox_head=dict(
        strides=[4, 8, 16, 32, 64, 128],
        regress_ranges=((-1, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1e8)),
        anchor_generator=dict(type='AnchorGenerator', ratios=[1.0], octave_base_scale=8,
                              scales_per_octave=1, center_offset=0.0,
                              strides=[4, 8, 16, 32, 64, 128])))
