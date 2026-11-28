"""RGB-T TEACHER on KAIST for cross-modal distillation. Not a thermal-only method.

Same recipe, FPN, VFNet head, schedule and augmentation as kaist_baseline.py. Differences:
  * LoadKAISTVisiblePair after LoadImageFromFile in train AND test pipelines (6-ch input);
  * PairedDetDataPreprocessor (thermal half identical to the baseline path);
  * backbone = DualStreamResNet(two ImageNet ResNet-50s, average-initialized halfway fusion).
Gate before any distillation: on KAIST test, persons >=32px at FPPI .1, the
teacher's COLD recall must be >= .35 (IR-only baseline about .20; published RGB-T .39-.57).
"""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] + [
    'projects.datasets.transforms.paired_visible',
    'projects.models.data_preprocessors.paired_preprocessor',
    'projects.models.backbones.dual_stream_resnet'], allow_failed_imports=False)
_resnet = _base_.model['backbone']
model = dict(
    data_preprocessor=dict(type='PairedDetDataPreprocessor'),
    # FPN start_level=1 reads C3-C5 only, so C2 gets no learnable fusion (DDP-safe).
    backbone=dict(_delete_=True, type='DualStreamResNet', resnet_cfg=_resnet, fuse_levels=(1, 2, 3)))
_pair = dict(type='LoadKAISTVisiblePair')
_train = list(_base_.train_dataloader['dataset']['pipeline'])
_test = list(_base_.val_dataloader['dataset']['pipeline'])
train_dataloader = dict(dataset=dict(pipeline=_train[:1] + [_pair] + _train[1:]))
val_dataloader = dict(dataset=dict(pipeline=_test[:1] + [_pair] + _test[1:]))
test_dataloader = val_dataloader
