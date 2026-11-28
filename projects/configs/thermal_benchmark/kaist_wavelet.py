"""Stem mechanism arm (wavelet) on the kaist baseline: only ResNet stem maxpool changes."""
_base_ = './kaist_baseline.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.models.backbones.resnet_stem_variant'],
                      allow_failed_imports=False)
model = dict(backbone=dict(type='ResNetStemVariant', stem_mode='wavelet'))
