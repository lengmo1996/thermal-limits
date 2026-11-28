"""Strengthening, larger backbone: VFNet with Swin-T instead of ResNet-50 on kaist.

Identical to ../thermal_benchmark/kaist_baseline.py except backbone (Swin-T, ImageNet-1k weights from
data/pretrained, sha256 in SHA256SUMS.txt), FPN in_channels, and the standard Swin detection
optimizer (AdamW lr 1e-4, wd .05, no decay on norms/position tables), AMP. Same pipeline/36 epochs/batch 16.
"""
_base_ = '../thermal_benchmark/kaist_baseline.py'
CKPT = 'data/pretrained/swin_tiny_patch4_window7_224.pth'
model = dict(
    backbone=dict(_delete_=True, type='SwinTransformer', embed_dims=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                  window_size=7, mlp_ratio=4, qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                  drop_path_rate=0.2, patch_norm=True, out_indices=(1, 2, 3), with_cp=False, convert_weights=True,
                  init_cfg=dict(type='Pretrained', checkpoint=CKPT)),
    # C3-C5 only: Swin adds a norm per output index, and an unused C2 norm gets no gradient (DDP error).
    # in_channels[0:] with start_level 0 is the same FPN as the R50 four-input start_level 1.
    neck=dict(in_channels=[192, 384, 768], start_level=0))
optim_wrapper = dict(_delete_=True, type='AmpOptimWrapper', loss_scale='dynamic', accumulative_counts=2,
                     optimizer=dict(type='AdamW', lr=0.0001, betas=(0.9, 0.999), weight_decay=0.05),
                     paramwise_cfg=dict(custom_keys={'absolute_pos_embed': dict(decay_mult=0.),
                                                     'relative_position_bias_table': dict(decay_mult=0.),
                                                     'norm': dict(decay_mult=0.)}))
