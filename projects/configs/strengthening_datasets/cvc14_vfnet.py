"""Strengthening, dataset breadth: VFNet R50 (thermal benchmark recipe) on cvc14.

official split (train 3618 / test 1434 images, 640x471 .tif). Same model/pipeline/36 epochs/batch 16/AMP as ../thermal_benchmark/kaist_baseline.py; only
dataset paths and the evaluator (COCO AP; attribute metrics via projects/tools/tir_diagnostic.py) change.
No best-checkpoint selection.
"""
_base_ = '../thermal_benchmark/kaist_baseline.py'
data_root = 'data/CVC-14_coco/'
classes = ('person',)
train_dataloader = dict(dataset=dict(data_root=data_root, metainfo=dict(classes=classes),
                                     ann_file='annotations/instances_train2017.json', data_prefix=dict(img='train2017/')))
val_dataloader = dict(dataset=dict(data_root=data_root, metainfo=dict(classes=classes),
                                   ann_file='annotations/instances_val2017.json', data_prefix=dict(img='val2017/')))
test_dataloader = val_dataloader
val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root+'annotations/instances_val2017.json', metric='bbox', format_only=False)
test_evaluator = val_evaluator
