_base_ = [
    '../_base_/models/vfnet_toif_r50_fpn.py',
    '../_base_/datasets/LLVIP_detection.py',
    '../_base_/schedules/schedule_3x.py',
    '../_base_/default_runtime.py',
]

custom_imports = dict(
    imports=[
        'projects.models.layers.thermal_information_focus',
        'projects.models.detectors.vfnet_toif',
    ],
    allow_failed_imports=False)

classes = ('person', )
model = dict(bbox_head=dict(num_classes=1))
train_dataloader = dict(dataset=dict(metainfo=dict(classes=classes)))
val_dataloader = dict(dataset=dict(metainfo=dict(classes=classes)))
test_dataloader = dict(dataset=dict(metainfo=dict(classes=classes)))

# LLVIP must not use the CVC14 evaluator's hard-coded day/night split.
val_evaluator = dict(
    _delete_=True,
    type='CocoMetric',
    ann_file='data/LLVIP_coco/annotations/instances_val2017.json',
    metric='bbox',
    format_only=False)
test_evaluator = val_evaluator
