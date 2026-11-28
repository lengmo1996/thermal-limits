"""Strengthening, dataset breadth: VFNet R50 (thermal benchmark recipe) on scut.

official test 4104 images; train = every 5th image by id of the official 10x train file (10796 images; derived/, official file unchanged). Same model/pipeline/36 epochs/batch 16/AMP as ../thermal_benchmark/kaist_baseline.py; only
dataset paths and the evaluator (COCO AP; attribute metrics via projects/tools/tir_diagnostic.py) change.
No best-checkpoint selection.
"""
_base_ = '../thermal_benchmark/kaist_baseline.py'
data_root = 'data/SCUT_FIR_coco/'
classes = ('person',)
train_dataloader = dict(dataset=dict(data_root=data_root, metainfo=dict(classes=classes),
                                     ann_file='derived/scut_train_10x_class1_every5.json', data_prefix=dict(img='train2017/')))
val_dataloader = dict(dataset=dict(data_root=data_root, metainfo=dict(classes=classes),
                                   ann_file='annotations/scut_test_1x_class1.json', data_prefix=dict(img='val2017/')))
test_dataloader = val_dataloader
val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=data_root+'annotations/scut_test_1x_class1.json', metric='bbox', format_only=False)
test_evaluator = val_evaluator
