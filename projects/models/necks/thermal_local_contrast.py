"""Thermal local-contrast neck: center-surround z-scores added residually to FPN levels.

Motivation: on KAIST/FLIR the dominant misses are small and
LOW-local-thermal-contrast targets, and the measured contrast is a center-vs-ring
z-score. This module computes, per channel and per FPN level, the center-surround
z-score z_k = (F - mu_k) / sqrt(var_k + eps) for several surround sizes k
(mu_k/var_k exclude the center cell and use true border counts). It maps them
through a small shared projection and adds them back through a per-channel scale;
both init modes make the module an exact identity at initialization.
Division by the local surround std amplifies weak but consistent differences; a
plain convolution cannot express this. Statistics are computed in FP32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmdet.registry import MODELS


def surround_zscore(x, k, eps):
    """Per-channel center-surround z-score; surround = k x k window minus center."""
    pad = k//2
    ones = torch.ones_like(x[:1, :1])
    n = F.avg_pool2d(ones, k, 1, pad, count_include_pad=True)*k*k - 1
    s1 = F.avg_pool2d(x, k, 1, pad, count_include_pad=True)*k*k - x
    s2 = F.avg_pool2d(x*x, k, 1, pad, count_include_pad=True)*k*k - x*x
    n = n.clamp_min(1.)
    mu = s1/n
    var = (s2/n - mu*mu).clamp_min(0.)
    return (x - mu)/torch.sqrt(var + eps)


@MODELS.register_module()
class ThermalLocalContrast(BaseModule):

    def __init__(self, in_channels=256, kernel_sizes=(3, 5, 9), hidden_channels=128,
                 eps=1e-2, z_clip=10., num_groups=32, init_mode='gamma_zero', init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if any(k < 3 or k % 2 == 0 for k in kernel_sizes):
            raise ValueError('Surround kernels must be odd and >= 3')
        self.kernel_sizes = tuple(kernel_sizes)
        self.eps, self.z_clip = float(eps), float(z_clip)
        self.reduce = nn.Conv2d(in_channels*len(kernel_sizes), hidden_channels, 1, bias=False)
        self.norm = nn.GroupNorm(num_groups, hidden_channels)
        self.expand = nn.Conv2d(hidden_channels, in_channels, 1)
        # 'conv_zero' (used in the paper): last 1x1 conv zero-initialized and gamma=1, an exact
        # identity at init whose projection receives a normal gradient at once.
        # 'gamma_zero': gamma=0 with a random projection, also an identity at init, but the
        # projection gets no gradient and gamma's gradient is tiny, so the trained output
        # scale stays near zero.
        if init_mode not in ('gamma_zero', 'conv_zero'):
            raise ValueError('init_mode must be gamma_zero or conv_zero')
        self.init_mode = init_mode
        self.gamma = nn.Parameter(torch.full((1, in_channels, 1, 1), 0. if init_mode == 'gamma_zero' else 1.))

    def init_weights(self):
        super().init_weights()
        if self.init_mode == 'conv_zero':
            nn.init.zeros_(self.expand.weight); nn.init.zeros_(self.expand.bias)

    def contrast(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            z = torch.cat([surround_zscore(xf, k, self.eps) for k in self.kernel_sizes], 1)
            return z.clamp(-self.z_clip, self.z_clip)

    def forward(self, inputs):
        outputs = []
        for x in inputs:
            z = self.contrast(x).to(x.dtype)
            y = self.expand(F.relu(self.norm(self.reduce(z))))
            outputs.append(x + self.gamma.to(x.dtype)*y)
        return tuple(outputs)
