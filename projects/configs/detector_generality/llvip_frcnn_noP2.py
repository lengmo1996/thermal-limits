"""Resolution intervention for Faster R-CNN on llvip: REMOVE the stride-4 level (P2).

FPN start_level 1 -> P3-P5 + max-pooled P6 (strides 8-64); RPN anchor strides and RoI
extractor strides shifted accordingly. Everything else identical to llvip_frcnn.py.
Mirrors VFNet+P2 (which ADDS stride 4): both test whether a benchmark is resolution-limited.
"""
_base_ = './llvip_frcnn.py'
model = dict(
    neck=dict(start_level=1, num_outs=4),
    rpn_head=dict(anchor_generator=dict(strides=[8, 16, 32, 64])),
    roi_head=dict(bbox_roi_extractor=dict(featmap_strides=[8, 16, 32])))
