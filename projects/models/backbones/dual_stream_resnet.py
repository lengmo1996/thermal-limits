"""Two-stream (thermal + visible) ResNet with halfway fusion at every output level.

RGB-T TEACHER backbone for cross-modal distillation. Input is the 6-channel
tensor from PairedDetDataPreprocessor (0:3 thermal, 3:6 visible, both normalized). Each
stream is an ordinary ImageNet-initialized ResNet. At each level the two feature maps are
concatenated and fused by a 1x1 conv initialized to the average [I/2, I/2], so at init the
fused feature is the mean of the two streams. Output channels equal a single ResNet, so the
FPN and VFNet head configs are unchanged. Only levels in `fuse_levels` get a learnable
fusion conv; the others return the parameter-free mean. This matters because VFNet's FPN
starts at C3, so a C2 fusion conv would never receive a gradient, and DDP would fail.
"""
import torch
from torch import nn
from mmengine.model import BaseModule
from mmdet.registry import MODELS


@MODELS.register_module()
class DualStreamResNet(BaseModule):

    def __init__(self, resnet_cfg, fuse_levels=(0, 1, 2, 3), init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        resnet_cfg = dict(resnet_cfg, type=resnet_cfg.get('type', 'ResNet'))
        self.thermal = MODELS.build(dict(resnet_cfg))
        self.visible = MODELS.build(dict(resnet_cfg))
        widths = [256 * 2**i for i in range(4)]
        self.out_indices = tuple(resnet_cfg.get('out_indices', (0, 1, 2, 3)))
        self.fuse_levels = tuple(fuse_levels)
        if not set(self.fuse_levels) <= set(self.out_indices):
            raise ValueError('fuse_levels must be a subset of out_indices')
        self.fuse = nn.ModuleDict({str(i): nn.Conv2d(2 * widths[i], widths[i], 1) for i in self.fuse_levels})

    def init_weights(self):
        super().init_weights()
        for conv in self.fuse.values():
            c = conv.out_channels
            with torch.no_grad():
                conv.weight.zero_(); conv.bias.zero_()
                eye = torch.eye(c).view(c, c, 1, 1) * .5
                conv.weight[:, :c] = eye; conv.weight[:, c:] = eye

    def forward(self, x):
        if x.shape[1] != 6:
            raise ValueError(f'DualStreamResNet expects 6-channel thermal+visible input, got {x.shape[1]}')
        t, v = self.thermal(x[:, :3]), self.visible(x[:, 3:])
        return tuple(self.fuse[str(i)](torch.cat([a, b], 1)) if str(i) in self.fuse else (a + b) / 2
                     for i, a, b in zip(self.out_indices, t, v))
