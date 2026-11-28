"""P2 (stride 4) on the LLVIP clean baseline: final-recipe check.

Same P2 changes as flir_p2.py / kaist_p2.py; everything else is the LLVIP clean baseline
(localization_infodrop/baseline.py), compared with its completed seeds 0/1/2.
Acceptance: mean AP (seeds 0/1) >= baseline mean (61.733).
"""
_base_ = '../localization_infodrop/baseline.py'
model = dict(
    neck=dict(start_level=0, num_outs=6),
    bbox_head=dict(
        strides=[4, 8, 16, 32, 64, 128],
        regress_ranges=((-1, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1e8)),
        anchor_generator=dict(type='AnchorGenerator', ratios=[1.0], octave_base_scale=8,
                              scales_per_octave=1, center_offset=0.0,
                              strides=[4, 8, 16, 32, 64, 128])))
