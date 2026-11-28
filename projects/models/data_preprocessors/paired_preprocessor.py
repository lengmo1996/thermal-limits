"""DetDataPreprocessor that also accepts 6-channel thermal+visible inputs.

3-channel inputs (thermal-only evaluation, ordinary datasets) follow the parent path
unchanged. For 6-channel inputs, channels 0:3 (thermal) go through EXACTLY the parent
path (BGR->RGB, ImageNet mean/std, pad with 0 after normalization), so the student sees
bit-identical thermal tensors to the thermal-only baseline. Channels 3:6 (visible) get
the same conversion, normalization and padding, and are concatenated as channels 3:6.
"""
import torch
from mmengine.model.base_model.data_preprocessor import ImgDataPreprocessor
from mmengine.utils import is_seq_of
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.registry import MODELS


@MODELS.register_module()
class PairedDetDataPreprocessor(DetDataPreprocessor):

    def forward(self, data, training=False):
        inputs = data['inputs']
        if not (is_seq_of(inputs, torch.Tensor) and inputs[0].shape[0] == 6):
            return super().forward(data, training)
        if self.batch_augments is not None:
            raise RuntimeError('Batch augments are not supported for paired inputs')
        out = super().forward(dict(data, inputs=[x[:3] for x in inputs]), training)
        vis = ImgDataPreprocessor.forward(self, dict(inputs=[x[3:] for x in inputs], data_samples=None), training)
        if vis['inputs'].shape[-2:] != out['inputs'].shape[-2:]:
            raise RuntimeError('Thermal/visible padding mismatch')
        out['inputs'] = torch.cat([out['inputs'], vis['inputs']], 1)
        return out
