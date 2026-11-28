"""Fusion of the two accepted components on kaist: P2 (FPN start_level 0, 6 levels) + wavelet stem.

Identical to kaist_p2.py except backbone -> ResNetStemVariant(stem_mode='wavelet') and its import.
Acceptance (projects/tools/acceptance.py): must be >= baseline, >= P2 alone and >= wavelet
alone on BOTH datasets.
"""
_base_ = './kaist_p2.py'
custom_imports = dict(imports=_base_.custom_imports['imports'] +
                      ['projects.models.backbones.resnet_stem_variant'],
                      allow_failed_imports=False)
model = dict(backbone=dict(type='ResNetStemVariant', stem_mode='wavelet'))
