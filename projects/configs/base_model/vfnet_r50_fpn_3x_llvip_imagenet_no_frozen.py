_base_ = ['../_base_/models/vfnet_r50_fpn.py',
    '../_base_/datasets/LLVIP_detection.py',
    '../_base_/schedules/schedule_3x.py', '../_base_/default_runtime.py'
]
custom_imports = dict(imports=['projects'], allow_failed_imports=False)

model = dict(
    backbone=dict(
        frozen_stages=-1,
        ),
    bbox_head=dict(num_classes=1),
                      )