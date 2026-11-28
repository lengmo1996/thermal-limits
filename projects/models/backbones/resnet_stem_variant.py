"""ResNet whose stem max-pool is swapped for a wavelet or anti-aliased variant.

Mechanism test for general thermal detection (missed small
targets keep a strong Haar high-frequency signature that stride-2 downsampling
discards). Only `self.maxpool` changes; every pretrained weight is untouched.

- wavelet: out = MaxPool3x3s2(x) + Conv1x1([LH, HL, HH](x)). The 1x1 conv over the
  orthonormal Haar high-frequency subbands is zero-initialized, so the backbone
  is bit-identical to the baseline at init. Unlike gamma-scaled residuals, the
  conv itself receives a gradient at step 1. It can only ADD high-frequency
  detail.
- maxblur: MaxBlurPool (Zhang, ICML 2019): MaxPool3x3s1, then a 3x3 binomial
  low-pass, then stride-2 subsampling. Removes high frequencies/aliasing (control).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.backbones import ResNet
from mmdet.registry import MODELS


def haar_highpass(x):
    """Orthonormal one-level Haar LH, HL, HH (stride 2), concatenated on channels."""
    if x.shape[-2] % 2 or x.shape[-1] % 2:
        x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode='replicate')
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.cat(((a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2), 1)


class WaveletMaxPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.high = nn.Conv2d(3*channels, channels, 1)
        nn.init.zeros_(self.high.weight); nn.init.zeros_(self.high.bias)

    def forward(self, x):
        y = self.pool(x)
        h = haar_highpass(x)
        if h.shape[-2:] != y.shape[-2:]:
            raise RuntimeError(f'Haar/maxpool shape mismatch {h.shape} vs {y.shape}')
        return y + self.high(h)


class MaxBlurPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1., 2., 1.])
        k = (k[:, None]*k[None, :])/16
        self.register_buffer('kernel', k.expand(channels, 1, 3, 3).contiguous(), persistent=False)
        self.channels = channels

    def forward(self, x):
        x = F.max_pool2d(x, 3, 1, 1)
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), self.kernel.to(x.dtype), groups=self.channels)
        return x[..., ::2, ::2]


@MODELS.register_module()
class ResNetStemVariant(ResNet):
    def __init__(self, *args, stem_mode='wavelet', **kwargs):
        super().__init__(*args, **kwargs)
        if stem_mode not in ('wavelet', 'maxblur'):
            raise ValueError('stem_mode must be wavelet or maxblur')
        if self.deep_stem:
            raise ValueError('Plain ResNet stem required')
        self.stem_mode = stem_mode
        channels = self.stem_channels
        self.maxpool = WaveletMaxPool(channels) if stem_mode == 'wavelet' else MaxBlurPool(channels)

    def init_weights(self):
        super().init_weights()
        if self.stem_mode == 'wavelet':
            # Re-assert identity after any pretrained/initializer pass.
            nn.init.zeros_(self.maxpool.high.weight); nn.init.zeros_(self.maxpool.high.bias)
