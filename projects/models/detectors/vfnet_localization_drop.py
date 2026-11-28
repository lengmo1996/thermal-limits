"""Ordinary VFNet inference, training-only parameter-free spatial dropout."""
from mmengine.logging import MessageHub
from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.registry import MODELS
from projects.models.layers.localization_infodrop import LocalizationInfoDrop
from projects.models.dense_heads.vfnet_localization_drop_head import VFNetLocalizationDropHead  # noqa: F401


@MODELS.register_module()
class VFNetLocalizationDrop(SingleStageDetector):
    def __init__(self, dropout, clean_start_epoch=32, **kwargs):
        super().__init__(**kwargs)
        self.information_dropout = LocalizationInfoDrop(**dropout)
        self.clean_start_epoch = clean_start_epoch

    def loss(self, batch_inputs, batch_data_samples):
        features = self.extract_feat(batch_inputs)
        epoch = MessageHub.get_current_instance().get_info('epoch') or 0
        active = self.training and epoch < self.clean_start_epoch and self.information_dropout.method != 'baseline'
        stats = {}
        if active:
            # All four masked groups use this identical probe; no extra parameters.
            utilities, _ = self.bbox_head.sensitivity(features, batch_data_samples)
            strides = [s[0] if isinstance(s, (tuple, list)) else s for s in self.bbox_head.strides]
            features, stats = self.information_dropout(
                features, batch_data_samples, strides, utilities,
                offset=self.bbox_head.fcos_prior_generator.offset)
        losses = self.bbox_head.loss(features, batch_data_samples)
        scalar = features[0].new_tensor
        # Fixed log keys on all ranks/epochs; none are optimized as losses.
        losses['drop_active'] = scalar(float(active))
        losses['drop_fraction'] = scalar(stats.get('dropped', 0)/max(stats.get('valid', 0), 1))
        losses['drop_support_fraction'] = scalar(stats.get('support_dropped', 0)/max(stats.get('support', 0), 1))
        losses['drop_erased_instances'] = scalar(stats.get('erased_instances', 0))
        return losses
