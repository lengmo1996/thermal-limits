"""Export detached targets from the SAME assignment used by stock VFNet loss."""
import torch

from mmdet.models.dense_heads.vfnet_head import VFNetHead
from mmdet.models.task_modules.prior_generators import anchor_inside_flags
from mmdet.models.utils import unpack_gt_instances
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_overlaps


@MODELS.register_module()
class VFNetQualityHead(VFNetHead):
    """Parameter-free VFNet extension; unchanged head forward and detection loss.

    Captures per-image sampling results and per-level regression targets while
    the upstream loss executes once. No second assignment, no second forward,
    no persistent tensor cache after return (also cleared on exceptions).
    Requires the repository's ATSS, one-prior, decoded-box VFNet configuration.
    The upstream VFNet AMP dtype fix is still needed.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.use_atss or not self.reg_decoded_bbox or self.num_base_priors != 1:
            raise ValueError('Quality targets require ATSS, decoded GT, one prior')
        self._quality_capture = None

    def _get_targets_single(self, flat_anchors, valid_flags, num_level_anchors,
                            gt_instances, img_meta, gt_instances_ignore=None,
                            unmap_outputs=True):
        result = super()._get_targets_single(
            flat_anchors, valid_flags, num_level_anchors, gt_instances,
            img_meta, gt_instances_ignore, unmap_outputs=unmap_outputs)
        if self._quality_capture is not None:
            if not unmap_outputs:
                raise ValueError('Quality capture requires unmapped full-grid targets')
            inside = anchor_inside_flags(flat_anchors, valid_flags,
                                         img_meta['img_shape'][:2],
                                         self.train_cfg['allowed_border'])
            sampling = result[-1]
            full_ids = flat_anchors.new_full((len(flat_anchors),), -1,
                                            dtype=torch.long)
            full_positions = inside.nonzero(as_tuple=False).flatten()
            full_ids[full_positions[sampling.pos_inds]] = sampling.pos_assigned_gt_inds
            self._quality_capture['image_gt_ids'].append(full_ids.detach())
        return result

    def get_targets(self, cls_scores, mlvl_points, batch_gt_instances,
                    batch_img_metas, batch_gt_instances_ignore=None):
        result = super().get_targets(cls_scores, mlvl_points, batch_gt_instances,
                                     batch_img_metas, batch_gt_instances_ignore)
        if self._quality_capture is not None:
            self._quality_capture['targets'] = result
            self._quality_capture['points'] = mlvl_points
        return result

    @torch.no_grad()
    def _export_quality(self, refined_predictions, capture, batch_gt_instances):
        labels, _, bbox_targets, _ = capture['targets']
        points = capture['points']
        ids = torch.stack(capture['image_gt_ids'])
        if ids.shape[0] != len(batch_gt_instances):
            raise RuntimeError('Incomplete per-image assignment capture')
        # IDs are unique across images and shared across pyramid levels.
        offset = 0
        for index, gt in enumerate(batch_gt_instances):
            positive = ids[index] >= 0
            ids[index, positive] += offset
            offset += len(gt)
        level_sizes = [pred.shape[-2] * pred.shape[-1]
                       for pred in refined_predictions]
        ids_by_level = ids.split(level_sizes, dim=1)
        output = []
        for pred, label, distances, point, level_ids in zip(
                refined_predictions, labels, bbox_targets, points, ids_by_level):
            n, _, height, width = pred.shape
            flat_ids = level_ids.reshape(-1)
            positive = (label >= 0) & (label < self.num_classes)
            if not torch.equal(positive, flat_ids >= 0):
                raise RuntimeError('Captured instance IDs disagree with VFNet positives')
            quality = pred.new_zeros((n * height * width,), dtype=torch.float32)
            if positive.any():
                repeated_points = point.repeat(n, 1)[positive].float()
                prediction = pred.detach().float().permute(0, 2, 3, 1).reshape(-1, 4)
                decoded = self.bbox_coder.decode(repeated_points, prediction[positive])
                target = self.bbox_coder.decode(
                    repeated_points, distances.detach().float()[positive])
                quality[positive] = bbox_overlaps(
                    decoded, target, is_aligned=True).clamp(0, 1)
            output.append(dict(iou=quality.reshape(n, 1, height, width).detach(),
                               instance_ids=level_ids.reshape(n, 1, height, width).detach()))
        return tuple(output)

    def loss_and_quality_targets(self, features, batch_data_samples):
        if self._quality_capture is not None:
            raise RuntimeError('Reentrant quality capture is unsupported')
        outputs = self(features)
        gt, ignored, metas = unpack_gt_instances(batch_data_samples)
        capture = dict(image_gt_ids=[])
        self._quality_capture = capture
        try:
            losses = self.loss_by_feat(*outputs, gt, metas, ignored)
            # Do not propagate gradients from the attention target into boxes.
            with torch.autocast(device_type=outputs[2][0].device.type, enabled=False):
                quality = self._export_quality(outputs[2], capture, gt)
            return losses, quality
        finally:
            self._quality_capture = None
