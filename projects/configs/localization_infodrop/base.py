"""Common 36e seed0 recipe. Last four epochs clean; no detector warm start."""
_base_ = '../toif_diagnostics/full_reference.py'

model = dict(_base_.model)
model.pop('information_focus')
model['_delete_'] = True
model['type'] = 'VFNetLocalizationDrop'
model['bbox_head'] = dict(model['bbox_head'], type='VFNetLocalizationDropHead')
model['dropout'] = dict(method='baseline', levels=(0, 1), rate=.1,
                       temperature=.5, gamma=1., retain_fraction=.5)
model['clean_start_epoch'] = 32
custom_imports = dict(imports=['projects.models.detectors.vfnet_localization_drop'],
                      allow_failed_imports=False)
