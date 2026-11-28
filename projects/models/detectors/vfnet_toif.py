# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, Tuple

from torch import Tensor

from mmdet.models.detectors.single_stage import SingleStageDetector
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig


@MODELS.register_module()
class VFNetTOIF(SingleStageDetector):
    """VFNet with thermal object-aware information focusing.

    The information-focus module refines backbone features before the neck.
    Its auxiliary objectives are only evaluated in loss mode; prediction and
    tensor mode reuse :class:`SingleStageDetector` through ``extract_feat``.

    Args:
        backbone: Backbone configuration.
        neck: Neck configuration.
        bbox_head: Bounding-box head configuration.
        information_focus: Thermal information-focus module configuration.
        train_cfg: Training configuration. Defaults to None.
        test_cfg: Testing configuration. Defaults to None.
        data_preprocessor: Input data-preprocessor configuration. Defaults to
            None.
        init_cfg: Initialization configuration. Defaults to None.
    """

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 information_focus: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)
        self.information_focus = MODELS.build(information_focus)

    def _extract_feat_with_aux(
            self, batch_inputs: Tensor
    ) -> Tuple[Tuple[Tensor, ...], Dict[str, object]]:
        """Extract neck features and retain focus state for auxiliary loss."""
        backbone_features = self.backbone(batch_inputs)
        focused_features, auxiliary = self.information_focus(backbone_features)
        if self.with_neck:
            focused_features = self.neck(focused_features)
        return focused_features, auxiliary

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> dict:
        """Calculate detection and information-focus losses."""
        features, auxiliary = self._extract_feat_with_aux(batch_inputs)
        losses = self.bbox_head.loss(features, batch_data_samples)
        focus_losses = self.information_focus.loss(auxiliary,
                                                   batch_data_samples)

        duplicate_keys = losses.keys() & focus_losses.keys()
        if duplicate_keys:
            names = ', '.join(sorted(duplicate_keys))
            raise KeyError(f'Duplicate detector/focus loss keys: {names}')
        losses.update(focus_losses)
        return losses

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor, ...]:
        """Extract deterministic information-focused pyramid features."""
        features, _ = self._extract_feat_with_aux(batch_inputs)
        return features
