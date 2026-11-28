_base_ = ['../_base_/models/vfnet_infodrop_r50_fpn.py',
    '../_base_/datasets/LLVIP_detection.py',
    '../_base_/schedules/schedule_3x.py', '../_base_/default_runtime.py'
]
custom_imports = dict(imports=['projects.models.detectors.vfnet_infodrop','projects.models.backbones.resnet_info'], allow_failed_imports=False)

model_wrapper_cfg=dict(type='MMDistributedDataParallel',
                       find_unused_parameters=True)
model = dict(
    bbox_head=dict(num_classes=1),
                      )
