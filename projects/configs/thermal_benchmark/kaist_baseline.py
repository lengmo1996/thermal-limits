"""KAIST-IR baseline: SAME model/recipe/pipeline as the LLVIP clean baseline.

Official sanitized train (7601) / improved test (2252) split, unchanged; KAIST
has no separate val, so evaluation runs on test and NO best-checkpoint
selection is done (report the fixed epoch-36 result). Primary metric:
LAMR Reasonable-all (lower is better); COCO AP reported alongside.
"""
_base_ = '../localization_infodrop/baseline.py'
data_root = 'data/kaist_dataset_coco/'
classes = ('person',)
custom_imports = dict(imports=['projects.models.detectors.vfnet_localization_drop',
                               'projects.evaluation.metrics'], allow_failed_imports=False)
model = dict(bbox_head=dict(num_classes=1))
train_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=dict(classes=classes),
    ann_file='annotations/instances_train2017.json', data_prefix=dict(img='train2017/')))
val_dataloader = dict(dataset=dict(
    data_root=data_root, metainfo=dict(classes=classes),
    ann_file='annotations/instances_val2017.json', data_prefix=dict(img='val2017/')))
test_dataloader = val_dataloader
val_evaluator = [
    dict(type='CocoMetric', ann_file=data_root+'annotations/instances_val2017.json',
         metric='bbox', format_only=False),
    dict(type='KAISTMetric', ann_file=data_root+'annotations/instances_val2017.json',
         metric='bbox', format_only=False)]
test_evaluator = val_evaluator
default_hooks = dict(checkpoint=dict(save_best=None))
