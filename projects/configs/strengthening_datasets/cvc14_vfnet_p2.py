"""cvc14_vfnet.py plus exactly the P2 keys of ../thermal_benchmark/kaist_p2.py."""
_base_ = './cvc14_vfnet.py'
model = dict(
    neck=dict(start_level=0, num_outs=6),
    bbox_head=dict(
        strides=[4, 8, 16, 32, 64, 128],
        regress_ranges=((-1, 32), (32, 64), (64, 128), (128, 256), (256, 512), (512, 1e8)),
        anchor_generator=dict(type='AnchorGenerator', ratios=[1.0], octave_base_scale=8,
                              scales_per_octave=1, center_offset=0.0,
                              strides=[4, 8, 16, 32, 64, 128])))
