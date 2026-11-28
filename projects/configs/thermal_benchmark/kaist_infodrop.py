"""InfoDrop on the KAIST baseline (module transfer).

Same module settings as the LLVIP InfoDrop runs (ResNetInfoDrop with use_infodrop=True and
dropout_layers=0, detector VFNetInfoDrop, DDP find_unused_parameters=True). Everything else is kaist_baseline:
recipe, data, evaluator and the parameter-compatible VFNetLocalizationDropHead. The baseline's training-only
localization dropout (method 'baseline', i.e. off) and its clean_start_epoch belong to VFNetLocalizationDrop and
are removed with that detector class.
"""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.models.detectors.vfnet_infodrop', 'projects.models.backbones.resnet_info'],
                      allow_failed_imports=False)
model = dict(_base_.model)
model['_delete_'] = True
model['type'] = 'VFNetInfoDrop'
model.pop('dropout')
model.pop('clean_start_epoch')
model['backbone'] = dict(model['backbone'], type='ResNetInfoDrop', use_infodrop=True, dropout_layers=0)
model_wrapper_cfg = dict(type='MMDistributedDataParallel', find_unused_parameters=True)
