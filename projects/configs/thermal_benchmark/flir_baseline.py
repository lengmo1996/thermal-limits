"""FLIR-IR (ADAS v1.3 thermal_8_bit) baseline: SAME model/recipe/pipeline as LLVIP.

Standard train (8862) / val (1366) split, unchanged. Three classes
person/bicycle/car; dog (and other unused COCO ids) annotations are skipped by
CocoDataset and not evaluated. No best-checkpoint selection (fixed epoch 36).
Metrics: COCO AP / AP50, classwise.
"""
_base_ = '../localization_infodrop/baseline.py'
data_root = 'data/FLIR_COCO/'
classes = ('person', 'bicycle', 'car')
model = dict(bbox_head=dict(num_classes=3))
train_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=dict(classes=classes),
    ann_file='annotations/instances_train2017.json', data_prefix=dict(img='train2017/')))
val_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=dict(classes=classes),
    ann_file='annotations/instances_val2017.json', data_prefix=dict(img='val2017/')))
test_dataloader = val_dataloader
val_evaluator = dict(type='CocoMetric', ann_file=data_root+'annotations/instances_val2017.json',
                     metric='bbox', classwise=True, format_only=False)
test_evaluator = val_evaluator
default_hooks = dict(checkpoint=dict(save_best=None))
