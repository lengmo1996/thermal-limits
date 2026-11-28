"""Frozen training recipe for the September 2026 LLVIP TOIF diagnostics.

The completed TOIF seed-0 run is the full-method reference; it is not loaded
as initialization. Diagnostic leaves change auxiliary weights only.
"""
_base_ = '../base_model/vfnet_toif_r50_fpn_3x_llvip.py'

classes = ['person']
train_dataloader = dict(
    batch_size=2, num_workers=2,
    dataset=dict(metainfo=dict(classes=classes)))
val_dataloader = dict(dataset=dict(metainfo=dict(classes=classes)))
test_dataloader = dict(dataset=dict(metainfo=dict(classes=classes)))

optim_wrapper = dict(
    type='AmpOptimWrapper', loss_scale='dynamic', accumulative_counts=2,
    optimizer=dict(type='SGD', lr=0.002, momentum=0.9, weight_decay=0.0001))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
         end=1000),
    dict(type='MultiStepLR', begin=0, end=36, by_epoch=True,
         milestones=[16, 22, 34], gamma=0.1),
]
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=36, val_interval=1)
randomness = dict(seed=0, diff_rank_seed=True, deterministic=False)
auto_scale_lr = dict(enable=False, base_batch_size=16)
load_from = None
resume = False

default_hooks = dict(
    visualization=dict(draw=False),
    checkpoint=dict(save_best='coco/bbox_mAP', rule='greater',
                    max_keep_ckpts=3))
