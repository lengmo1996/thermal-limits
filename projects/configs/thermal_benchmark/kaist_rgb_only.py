"""KAIST RGB-only control: kaist_baseline with LoadKAISTVisibleOnly at pipeline index 1.

Analysis experiment (modality comparison under ONE recipe): IR-only (kaist_baseline) vs
RGB-only (this) vs RGB+IR (kaist_teacher_rgbt). Same annotations, model, schedule.
"""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] + [
    'projects.datasets.transforms.kaist_visible_only'], allow_failed_imports=False)
_vis = dict(type='LoadKAISTVisibleOnly')
_train = list(_base_.train_dataloader['dataset']['pipeline'])
_test = list(_base_.val_dataloader['dataset']['pipeline'])
train_dataloader = dict(dataset=dict(pipeline=_train[:1] + [_vis] + _train[1:]))
val_dataloader = dict(dataset=dict(pipeline=_test[:1] + [_vis] + _test[1:]))
test_dataloader = val_dataloader
