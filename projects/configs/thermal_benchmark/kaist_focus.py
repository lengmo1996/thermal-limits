"""Thermal focus attention (TOIF) on the KAIST baseline (module transfer).

The KAIST baseline descends from the LLVIP TOIF reference (toif_diagnostics/full_reference.py), whose
information_focus was removed in localization_infodrop/base.py. This config puts it back with the settings of the
LLVIP runs (base_model/vfnet_toif_r50_fpn_3x_llvip.py) and uses the VFNetTOIF detector.
Everything else is kaist_baseline: recipe, data, evaluator and the parameter-compatible VFNetLocalizationDropHead.
"""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.models.layers.thermal_information_focus', 'projects.models.detectors.vfnet_toif'],
                      allow_failed_imports=False)
model = dict(_base_.model)
model['_delete_'] = True
model['type'] = 'VFNetTOIF'
model.pop('dropout')
model.pop('clean_start_epoch')
model['information_focus'] = dict(
    type='ThermalInformationFocus', in_channels=[256, 512, 1024, 2048], embed_channels=32,
    selected_levels=(1, 2, 3), radii=(1, 3, 5), max_samples=128, init_attention=0.1,
    objectness_loss_weight=1.0, mi_loss_weight=0.1, sparse_loss_weight=0.01)
