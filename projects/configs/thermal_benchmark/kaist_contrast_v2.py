"""Contrast neck v2: thermal local-contrast neck on the kaist baseline (standard P3-P7), conv_zero init."""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.models.necks.thermal_local_contrast'],
                      allow_failed_imports=False)
model = dict(neck=[
    _base_.model['neck'],
    dict(type='ThermalLocalContrast', in_channels=256, kernel_sizes=(3, 5, 9),
         hidden_channels=128, eps=1e-2, init_mode='conv_zero')])
