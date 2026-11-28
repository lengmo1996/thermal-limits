# Copyright (c) OpenMMLab. All rights reserved.
"""Object-aware information focusing for thermal feature pyramids.

The local-information motivation follows Informative Dropout (Shi et al.,
ICML 2020), while this module changes the mechanism into deterministic,
continuous, object-supervised, cross-scale attention for dense detection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmdet.registry import MODELS
from mmdet.structures.bbox import get_box_tensor


def _is_positive_int(value: object) -> bool:
    """Return whether ``value`` is a positive, non-boolean integer."""
    return isinstance(value,
                      Integral) and not isinstance(value, bool) and value > 0


def _group_count(channels: int) -> int:
    """Choose a small GroupNorm group count that divides ``channels``."""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return groups


@MODELS.register_module()
class ThermalInformationFocus(nn.Module):
    """Focus a feature pyramid on object-related high-information regions.

    The module has three complementary signals for every selected level:

    1. a deterministic, multi-radius local information map estimated from
       local first and second moments;
    2. an objectness logit map supervised by projected ground-truth boxes;
    3. cosine consistency with adjacent feature levels.

    These signals produce a bounded residual attention.  The fusion layer is
    zero-initialized, so the initial attention is exactly neutral and the
    module initially preserves its input even though its learnable residual
    magnitude is initialized to ``init_attention``.

    Args:
        in_channels (int or Sequence[int]): Channel count shared by all
            selected levels, or the channel count of every input level.
        selected_levels (Sequence[int]): Zero-based feature levels to enhance.
        embed_channels (int): Channel count of information embeddings.
        radii (Sequence[int]): Radius of each local moment window.
        objectness_loss_weight (float): Objectness auxiliary loss weight.
        mi_loss_weight (float): Cross-level InfoNCE loss weight.
        sparse_loss_weight (float): Attention sparsity loss weight.
        max_samples (int): Maximum number of deterministic samples per
            adjacent-level InfoNCE direction.
        init_attention (float): Initial bounded residual magnitude in ``(0,1)``.
    """

    _EPS = 1e-6
    _MI_TEMPERATURE = 0.07

    def __init__(
        self,
        in_channels: Union[int, Sequence[int]],
        selected_levels: Sequence[int] = (1, 2, 3),
        embed_channels: int = 32,
        radii: Sequence[int] = (1, 3, 5),
        objectness_loss_weight: float = 1.0,
        mi_loss_weight: float = 0.1,
        sparse_loss_weight: float = 0.01,
        max_samples: int = 128,
        init_attention: float = 0.1,
    ) -> None:
        super().__init__()

        self.selected_levels = self._validate_levels(selected_levels)
        self.radii = self._validate_radii(radii)
        if not _is_positive_int(embed_channels):
            raise ValueError('embed_channels must be a positive integer')
        if not _is_positive_int(max_samples):
            raise ValueError('max_samples must be a positive integer')
        if not isinstance(init_attention, Real) or not math.isfinite(
                float(init_attention)) or not 0 < float(init_attention) < 1:
            raise ValueError('init_attention must be finite and in (0, 1)')

        loss_weights = {
            'objectness_loss_weight': objectness_loss_weight,
            'mi_loss_weight': mi_loss_weight,
            'sparse_loss_weight': sparse_loss_weight,
        }
        for name, value in loss_weights.items():
            if (not isinstance(value, Real) or isinstance(value, bool)
                    or not math.isfinite(float(value)) or value < 0):
                raise ValueError(
                    f'{name} must be a finite non-negative number')

        level_channels, canonical_channels = self._resolve_channels(
            in_channels)
        self.in_channels = canonical_channels
        self.embed_channels = int(embed_channels)
        self.objectness_loss_weight = float(objectness_loss_weight)
        self.mi_loss_weight = float(mi_loss_weight)
        self.sparse_loss_weight = float(sparse_loss_weight)
        self.max_samples = int(max_samples)

        norm_groups = _group_count(self.embed_channels)
        self.input_projections = nn.ModuleDict()
        self.radius_selectors = nn.ModuleDict()
        self.objectness_heads = nn.ModuleDict()
        self.query_projections = nn.ModuleDict()
        self.key_projections = nn.ModuleDict()
        self.attention_fusions = nn.ModuleDict()
        self.alpha_logits = nn.ParameterDict()

        alpha_logit = math.log(
            float(init_attention) / (1.0 - float(init_attention)))
        for level, channels in zip(self.selected_levels, level_channels):
            key = str(level)
            self.input_projections[key] = nn.Sequential(
                nn.Conv2d(channels, self.embed_channels, 1, bias=False),
                nn.GroupNorm(norm_groups, self.embed_channels),
                nn.SiLU(inplace=True),
            )
            self.radius_selectors[key] = nn.Linear(self.embed_channels,
                                                   len(self.radii))
            self.objectness_heads[key] = nn.Sequential(
                nn.Conv2d(
                    self.embed_channels,
                    self.embed_channels,
                    3,
                    padding=1,
                    groups=self.embed_channels,
                    bias=False),
                nn.GroupNorm(norm_groups, self.embed_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(self.embed_channels, 1, 1),
            )
            self.query_projections[key] = nn.Conv2d(
                self.embed_channels, self.embed_channels, 1, bias=False)
            self.key_projections[key] = nn.Conv2d(
                self.embed_channels, self.embed_channels, 1, bias=False)
            # [local information, objectness, semantic consistency,
            #  information * objectness] -> continuous attention.
            self.attention_fusions[key] = nn.Conv2d(4, 1, 1)
            nn.init.zeros_(self.attention_fusions[key].weight)
            nn.init.zeros_(self.attention_fusions[key].bias)
            nn.init.zeros_(self.radius_selectors[key].weight)
            nn.init.zeros_(self.radius_selectors[key].bias)
            self.alpha_logits[key] = nn.Parameter(torch.tensor(alpha_logit))

    @staticmethod
    def _validate_levels(levels: Sequence[int]) -> Tuple[int, ...]:
        if isinstance(levels,
                      (str, bytes)) or not isinstance(levels, Sequence):
            raise TypeError('selected_levels must be a sequence of integers')
        levels = tuple(levels)
        if not levels:
            raise ValueError('selected_levels must not be empty')
        if any(not isinstance(level, Integral) or isinstance(level, bool)
               for level in levels):
            raise TypeError('selected_levels must contain only integers')
        levels = tuple(int(level) for level in levels)
        if any(level < 0 for level in levels):
            raise ValueError('selected_levels must be non-negative')
        if any(left >= right for left, right in zip(levels, levels[1:])):
            raise ValueError('selected_levels must be unique and increasing')
        return levels

    @staticmethod
    def _validate_radii(radii: Sequence[int]) -> Tuple[int, ...]:
        if isinstance(radii, (str, bytes)) or not isinstance(radii, Sequence):
            raise TypeError('radii must be a sequence of integers')
        radii = tuple(radii)
        if not radii:
            raise ValueError('radii must not be empty')
        if any(not _is_positive_int(radius) for radius in radii):
            raise ValueError('radii must contain only positive integers')
        radii = tuple(int(radius) for radius in radii)
        if len(set(radii)) != len(radii):
            raise ValueError('radii must be unique')
        return radii

    def _resolve_channels(
        self, in_channels: Union[int, Sequence[int]]
    ) -> Tuple[Tuple[int, ...], Union[int, Tuple[int, ...]]]:
        if _is_positive_int(in_channels):
            channels = int(in_channels)
            return ((channels, ) * len(self.selected_levels), channels)
        if isinstance(in_channels,
                      (str, bytes)) or not isinstance(in_channels, Sequence):
            raise TypeError('in_channels must be an int or a sequence of ints')
        in_channels = tuple(in_channels)
        if not in_channels or any(not _is_positive_int(channels)
                                  for channels in in_channels):
            raise ValueError('in_channels must contain positive integers')
        if max(self.selected_levels) >= len(in_channels):
            raise ValueError('selected_levels contains an index outside '
                             'in_channels')
        canonical = tuple(int(channels) for channels in in_channels)
        selected = tuple(canonical[level] for level in self.selected_levels)
        return selected, canonical

    def _expected_channels(self, level: int) -> int:
        if isinstance(self.in_channels, int):
            return self.in_channels
        return self.in_channels[level]

    def _validate_features(self, features: Sequence[Tensor]) -> None:
        if isinstance(features,
                      (str, bytes)) or not isinstance(features, (tuple, list)):
            raise TypeError('features must be a tuple or list of tensors')
        if len(features) <= max(self.selected_levels):
            raise ValueError('features does not contain every selected level')
        batch_size = None
        for index, feature in enumerate(features):
            if not isinstance(feature, Tensor):
                raise TypeError(f'features[{index}] must be a tensor')
            if feature.ndim != 4:
                raise ValueError(
                    f'features[{index}] must have NCHW shape, got '
                    f'{tuple(feature.shape)}')
            if not feature.is_floating_point():
                raise TypeError(f'features[{index}] must be floating point')
            if batch_size is None:
                batch_size = feature.shape[0]
            elif feature.shape[0] != batch_size:
                raise ValueError('all feature levels must share a batch size')
        for level in self.selected_levels:
            actual = features[level].shape[1]
            expected = self._expected_channels(level)
            if actual != expected:
                raise ValueError(
                    f'features[{level}] has {actual} channels, expected '
                    f'{expected}')

    def _local_information(self, embedding: Tensor,
                           selector: nn.Module) -> Tuple[Tensor, Tensor]:
        """Estimate continuous local information without materializing patches."""
        original_dtype = embedding.dtype
        # Moment calculations in float32 prevent half-precision squared-value
        # overflow and cancellation from becoming NaN.
        statistics = (
            embedding.float() if embedding.dtype
            in (torch.float16, torch.bfloat16) else embedding)
        statistics_sq = statistics.square()
        radius_maps: List[Tensor] = []
        for radius in self.radii:
            kernel_size = 2 * radius + 1
            packed = torch.cat((statistics, statistics_sq), dim=1)
            moments = F.avg_pool2d(
                packed,
                kernel_size=kernel_size,
                stride=1,
                padding=radius,
                count_include_pad=False)
            local_mean, local_mean_sq = moments.chunk(2, dim=1)
            distance = (statistics_sq - 2 * statistics * local_mean +
                        local_mean_sq).mean(
                            dim=1, keepdim=True)
            distance = distance.clamp_min(0)
            scale = distance.mean(
                dim=(-2, -1), keepdim=True).clamp_min(self._EPS)
            normalized_distance = (distance / scale).clamp(max=20)
            # A bounded, monotonic counterpart of negative log similarity.
            radius_maps.append(-torch.expm1(-normalized_distance))

        pooled = F.adaptive_avg_pool2d(embedding, 1).flatten(1)
        radius_weights = F.softmax(selector(pooled), dim=1)
        stacked = torch.stack(radius_maps, dim=1).to(original_dtype)
        information = (stacked *
                       radius_weights[:, :, None, None, None]).sum(dim=1)
        return information.clamp(0, 1), radius_weights

    @staticmethod
    def _resize(feature: Tensor, size: Tuple[int, int]) -> Tensor:
        if feature.shape[-2:] == size:
            return feature
        return F.interpolate(
            feature, size=size, mode='bilinear', align_corners=False)

    def forward(
        self, features: Sequence[Tensor]
    ) -> Tuple[Tuple[Tensor, ...], Dict[str, object]]:
        """Enhance selected feature levels and return auxiliary loss inputs."""
        self._validate_features(features)

        embeddings: List[Tensor] = []
        information_maps: List[Tensor] = []
        radius_weights: List[Tensor] = []
        objectness_logits: List[Tensor] = []
        queries: List[Tensor] = []
        keys: List[Tensor] = []
        for level in self.selected_levels:
            module_key = str(level)
            embedding = self.input_projections[module_key](features[level])
            information, weights = self._local_information(
                embedding, self.radius_selectors[module_key])
            embeddings.append(embedding)
            information_maps.append(information)
            radius_weights.append(weights)
            objectness_logits.append(
                self.objectness_heads[module_key](embedding))
            queries.append(
                F.normalize(
                    self.query_projections[module_key](embedding),
                    dim=1,
                    eps=self._EPS))
            keys.append(
                F.normalize(
                    self.key_projections[module_key](embedding),
                    dim=1,
                    eps=self._EPS))

        semantic_maps: List[Tensor] = []
        for index, query in enumerate(queries):
            adjacent_maps: List[Tensor] = []
            if index > 0:
                previous_key = self._resize(keys[index - 1], query.shape[-2:])
                previous_key = F.normalize(previous_key, dim=1, eps=self._EPS)
                adjacent_maps.append(
                    (query * previous_key).sum(dim=1, keepdim=True))
            if index + 1 < len(keys):
                next_key = self._resize(keys[index + 1], query.shape[-2:])
                next_key = F.normalize(next_key, dim=1, eps=self._EPS)
                adjacent_maps.append(
                    (query * next_key).sum(dim=1, keepdim=True))
            if adjacent_maps:
                cosine = torch.stack(adjacent_maps, dim=0).mean(dim=0)
                semantic = ((cosine + 1) * 0.5).clamp(0, 1)
            else:
                semantic = query.new_full(
                    (query.shape[0], 1, *query.shape[-2:]), 0.5)
            semantic_maps.append(semantic)

        enhanced = list(features)
        attention_maps: List[Tensor] = []
        attention_logits: List[Tensor] = []
        alphas: List[Tensor] = []
        for index, level in enumerate(self.selected_levels):
            module_key = str(level)
            objectness = objectness_logits[index].sigmoid()
            fusion_input = torch.cat(
                (information_maps[index], objectness, semantic_maps[index],
                 information_maps[index] * objectness),
                dim=1)
            attention_logit = self.attention_fusions[module_key](fusion_input)
            attention = attention_logit.sigmoid()
            alpha = self.alpha_logits[module_key].sigmoid()
            # Centered attention permits both suppression and enhancement.
            # Zero-initialized fusion yields attention=0.5 and exact identity.
            enhanced[level] = features[level] * (1 + alpha *
                                                 (2 * attention - 1))
            attention_maps.append(attention)
            attention_logits.append(attention_logit)
            alphas.append(alpha)

        auxiliary: Dict[str, object] = {
            'selected_levels': self.selected_levels,
            'information_maps': tuple(information_maps),
            'radius_weights': tuple(radius_weights),
            'objectness_logits': tuple(objectness_logits),
            'semantic_maps': tuple(semantic_maps),
            'attentions': tuple(attention_maps),
            'attention_logits': tuple(attention_logits),
            'alphas': tuple(alphas),
            'query_embeddings': tuple(queries),
            'key_embeddings': tuple(keys),
        }
        return tuple(enhanced), auxiliary

    @staticmethod
    def _shape_from_meta(value: object, name: str) -> Tuple[int, int]:
        if (not isinstance(value, Sequence) or isinstance(value, (str, bytes))
                or len(value) < 2):
            raise ValueError(f'{name} must contain height and width')
        height, width = value[:2]
        if (not isinstance(height, Integral)
                or not isinstance(width, Integral) or height <= 0
                or width <= 0):
            raise ValueError(f'{name} height and width must be positive ints')
        return int(height), int(width)

    def _build_masks(self, batch_data_samples: Sequence[object],
                     spatial_size: Tuple[int, int], device: torch.device,
                     dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        feature_h, feature_w = spatial_size
        foreground = torch.zeros(
            (len(batch_data_samples), 1, feature_h, feature_w),
            device=device,
            dtype=dtype)
        valid = torch.zeros_like(foreground, dtype=torch.bool)

        for batch_index, data_sample in enumerate(batch_data_samples):
            if not hasattr(data_sample, 'metainfo'):
                raise TypeError('each batch_data_sample must expose metainfo')
            meta = data_sample.metainfo
            batch_shape = meta.get(
                'batch_input_shape',
                meta.get('pad_shape', meta.get('img_shape')))
            if batch_shape is None:
                raise ValueError('batch_data_sample must define '
                                 'batch_input_shape, pad_shape, or img_shape')
            batch_h, batch_w = self._shape_from_meta(batch_shape,
                                                     'batch_input_shape')
            image_shape = meta.get('img_shape', batch_shape)
            image_h, image_w = self._shape_from_meta(image_shape, 'img_shape')
            image_h, image_w = min(image_h, batch_h), min(image_w, batch_w)

            valid_h = min(feature_h,
                          max(1, math.ceil(image_h * feature_h / batch_h)))
            valid_w = min(feature_w,
                          max(1, math.ceil(image_w * feature_w / batch_w)))
            valid[batch_index, :, :valid_h, :valid_w] = True

            gt_instances = getattr(data_sample, 'gt_instances', None)
            if gt_instances is None or not hasattr(gt_instances, 'bboxes'):
                continue
            boxes = get_box_tensor(gt_instances.bboxes)
            if boxes.numel() == 0:
                continue
            if boxes.ndim != 2 or boxes.shape[-1] != 4:
                raise ValueError('gt_instances.bboxes must have shape (N, 4)')
            boxes = boxes.detach().float().cpu()
            for x1, y1, x2, y2 in boxes.tolist():
                if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                    continue
                x1, x2 = max(0.0, x1), min(float(image_w), x2)
                y1, y2 = max(0.0, y1), min(float(image_h), y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                left = max(
                    0, min(valid_w - 1, math.floor(x1 * feature_w / batch_w)))
                right = max(left + 1,
                            min(valid_w, math.ceil(x2 * feature_w / batch_w)))
                top = max(
                    0, min(valid_h - 1, math.floor(y1 * feature_h / batch_h)))
                bottom = max(top + 1,
                             min(valid_h, math.ceil(y2 * feature_h / batch_h)))
                foreground[batch_index, :, top:bottom, left:right] = 1

        return foreground, valid

    @staticmethod
    def _balanced_objectness_loss(logits: Tensor, target: Tensor,
                                  valid: Tensor) -> Tensor:
        element_loss = F.binary_cross_entropy_with_logits(
            logits, target, reduction='none')
        positive = (target > 0.5) & valid
        negative = (~positive) & valid
        if positive.any():
            positive_loss = element_loss[positive].mean()
            if negative.any():
                return 0.5 * (positive_loss + element_loss[negative].mean())
            return positive_loss
        if negative.any():
            return element_loss[negative].mean()
        return logits.sum() * 0

    @staticmethod
    def _sample_indices(mask: Tensor, limit: int) -> Tensor:
        indices = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
        if indices.numel() <= limit:
            return indices
        # Evenly spaced deterministic subsampling avoids RNG-dependent losses.
        positions = torch.div(
            torch.arange(limit, device=indices.device) * indices.numel(),
            limit,
            rounding_mode='floor')
        return indices[positions]

    def _dense_infonce(self, anchor: Tensor, key: Tensor, foreground: Tensor,
                       valid: Tensor) -> Union[Tensor, None]:
        positive_limit = max(1, self.max_samples // 2)
        positive_indices = self._sample_indices(foreground & valid,
                                                positive_limit)
        if positive_indices.numel() == 0:
            return None
        remaining = max(1, self.max_samples - positive_indices.numel())
        negative_indices = self._sample_indices((~foreground) & valid,
                                                remaining)

        anchor_flat = anchor.permute(0, 2, 3, 1).reshape(-1, anchor.shape[1])
        key_flat = key.permute(0, 2, 3, 1).reshape(-1, key.shape[1])
        anchors = F.normalize(
            anchor_flat[positive_indices], dim=1, eps=self._EPS)
        positive_keys = F.normalize(
            key_flat[positive_indices], dim=1, eps=self._EPS)
        positive_logits = (anchors.float() * positive_keys.float()).sum(
            dim=1, keepdim=True)
        if negative_indices.numel() == 0:
            # A fully foreground feature map has no valid contrastive
            # negatives. Preserve a useful positive-alignment objective.
            return (1 - positive_logits).mean()
        negative_keys = F.normalize(
            key_flat[negative_indices], dim=1, eps=self._EPS)
        negative_logits = anchors.float() @ negative_keys.float().transpose(
            0, 1)
        # Other foreground positions are deliberately excluded: pedestrian
        # detection is commonly single-class, so treating them as negatives
        # would introduce false-negative semantic supervision.
        logits = torch.cat((positive_logits, negative_logits), dim=1)
        logits = logits / self._MI_TEMPERATURE
        labels = torch.zeros(
            positive_indices.numel(), device=logits.device, dtype=torch.long)
        return F.cross_entropy(logits, labels)

    def loss(self, aux_dict: Mapping[str, object],
             batch_data_samples: Sequence[object]) -> Dict[str, Tensor]:
        """Compute objectness, adjacent-level InfoNCE, and sparsity losses."""
        if not isinstance(aux_dict, Mapping):
            raise TypeError('aux_dict must be a mapping returned by forward')
        required_keys = ('selected_levels', 'objectness_logits', 'attentions',
                         'attention_logits', 'query_embeddings',
                         'key_embeddings')
        missing = [key for key in required_keys if key not in aux_dict]
        if missing:
            raise KeyError(f'aux_dict is missing keys: {missing}')
        if tuple(aux_dict['selected_levels']) != self.selected_levels:
            raise ValueError('aux_dict selected_levels does not match module')
        if isinstance(
                batch_data_samples,
            (str, bytes)) or not isinstance(batch_data_samples, Sequence):
            raise TypeError('batch_data_samples must be a sequence')

        objectness_logits = tuple(aux_dict['objectness_logits'])
        attentions = tuple(aux_dict['attentions'])
        attention_logits = tuple(aux_dict['attention_logits'])
        queries = tuple(aux_dict['query_embeddings'])
        keys = tuple(aux_dict['key_embeddings'])
        expected_count = len(self.selected_levels)
        if not all(
                len(items) == expected_count
                for items in (objectness_logits, attentions, attention_logits,
                              queries, keys)):
            raise ValueError('aux_dict has an inconsistent number of levels')
        if not objectness_logits:
            raise ValueError('aux_dict contains no objectness levels')
        batch_size = objectness_logits[0].shape[0]
        if len(batch_data_samples) != batch_size:
            raise ValueError('batch_data_samples length must match batch size')

        foreground_masks: List[Tensor] = []
        valid_masks: List[Tensor] = []
        objectness_losses: List[Tensor] = []
        sparse_losses: List[Tensor] = []
        for logits, attention, focus_logits in zip(objectness_logits,
                                                   attentions,
                                                   attention_logits):
            foreground, valid = self._build_masks(
                batch_data_samples,
                logits.shape[-2:],
                device=logits.device,
                dtype=logits.dtype)
            foreground_masks.append(foreground)
            valid_masks.append(valid)
            predictor_loss = self._balanced_objectness_loss(
                logits, foreground, valid)
            focus_loss = self._balanced_objectness_loss(
                focus_logits, foreground, valid)
            objectness_losses.append(0.5 * (predictor_loss + focus_loss))
            background = (foreground <= 0.5) & valid
            if background.any():
                sparse_losses.append(attention[background].mean())
            else:
                sparse_losses.append(attention.sum() * 0)

        loss_objectness = torch.stack(objectness_losses).mean()
        loss_sparse = torch.stack(sparse_losses).mean()

        mi_losses: List[Tensor] = []
        for index in range(expected_count - 1):
            target_size = queries[index + 1].shape[-2:]
            lower_query = self._resize(queries[index], target_size)
            lower_key = self._resize(keys[index], target_size)
            higher_query = queries[index + 1]
            higher_key = keys[index + 1]
            foreground = foreground_masks[index + 1].bool()
            valid = valid_masks[index + 1]
            forward_loss = self._dense_infonce(lower_query, higher_key,
                                               foreground, valid)
            reverse_loss = self._dense_infonce(higher_query, lower_key,
                                               foreground, valid)
            if forward_loss is not None:
                mi_losses.append(forward_loss)
            if reverse_loss is not None:
                mi_losses.append(reverse_loss)
        if mi_losses:
            loss_mi = torch.stack(mi_losses).mean()
        else:
            # Keep the zero connected to projections for distributed training
            # and for empty-ground-truth batches.
            loss_mi = sum(query.sum() * 0 for query in queries)

        return {
            'loss_toif_objectness':
            loss_objectness * self.objectness_loss_weight,
            'loss_toif_mi': loss_mi * self.mi_loss_weight,
            'loss_toif_sparse': loss_sparse * self.sparse_loss_weight,
        }
