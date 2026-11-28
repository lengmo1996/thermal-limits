"""Parameter-compatible VFNet head with a detached-feature sensitivity probe."""
import torch

from mmdet.models.utils import unpack_gt_instances
from mmdet.registry import MODELS
from projects.models.dense_heads.vfnet_quality_head import VFNetQualityHead


@MODELS.register_module()
class VFNetLocalizationDropHead(VFNetQualityHead):
    def loss_by_feat(self, cls_scores, bbox_preds, bbox_preds_refine, *args, **kwargs):
        # Common to ALL five groups. Avoid editing upstream for AMP compatibility.
        with torch.autocast(device_type=cls_scores[0].device.type, enabled=False):
            return super().loss_by_feat(
                [v.float() for v in cls_scores], [v.float() for v in bbox_preds],
                [v.float() for v in bbox_preds_refine], *args, **kwargs)

    def localization_terms(self, features, samples):
        """Per-GT mean initial+refined GIoU, same ATSS geometry, no collectives.

        This is a sensitivity proxy, not an extra training loss. GTs without an
        ATSS positive are reported, not assigned fabricated regression targets.
        """
        outputs = self(features)
        if len(outputs) != 3:
            raise RuntimeError('Localization probe requires training-mode VFNet head')
        cls, initial, refined = outputs
        gt, ignored, metas = unpack_gt_instances(samples)
        points = self.fcos_prior_generator.grid_priors(
            [x.shape[-2:] for x in cls], dtype=torch.float32, device=cls[0].device)
        capture = dict(image_gt_ids=[])
        if self._quality_capture is not None:
            raise RuntimeError('Reentrant assignment capture')
        self._quality_capture = capture
        try:
            with torch.no_grad():
                self.get_targets([v.detach() for v in cls], points, gt, metas, ignored)
        finally:
            self._quality_capture = None
        ids = torch.stack(capture['image_gt_ids'])
        offset = 0
        for b, instances in enumerate(gt):
            ids[b, ids[b] >= 0] += offset
            offset += len(instances)
        ids_by_level = ids.split([p.shape[-2]*p.shape[-1] for p in refined], 1)
        all_ids, all_terms = [], []
        for ini, ref, target, p, level_ids in zip(
                initial, refined, capture['targets'][2], points, ids_by_level):
            flat_ids = level_ids.flatten()
            pos = flat_ids >= 0
            if not pos.any():
                continue
            repeated = p.repeat(len(samples), 1)[pos]
            target_box = self.bbox_coder.decode(repeated, target.float()[pos]).detach()
            ini_box = self.bbox_coder.decode(repeated, ini.float().permute(0,2,3,1).reshape(-1,4)[pos])
            ref_box = self.bbox_coder.decode(repeated, ref.float().permute(0,2,3,1).reshape(-1,4)[pos])
            terms = (self.loss_bbox(ini_box, target_box, reduction_override='none')
                     + self.loss_bbox_refine(ref_box, target_box, reduction_override='none'))
            all_ids.append(flat_ids[pos]); all_terms.append(terms)
        if not all_ids:
            zero = sum(v.sum()*0 for v in features)
            return zero, dict(ids=ids.new_empty(0), terms=zero.reshape(1)[:0], gt_total=offset)
        ids_flat, terms = torch.cat(all_ids), torch.cat(all_terms)
        unique, inverse, counts = ids_flat.unique(return_inverse=True, return_counts=True)
        means = terms.new_zeros(len(unique)).scatter_add(0, inverse, terms)/counts
        return means.mean(), dict(ids=unique, terms=means, gt_total=offset)

    def sensitivity(self, features, samples):
        # Release this head graph BEFORE the real loss forward. No backbone graph,
        # optimizer gradients, GradScaler dependence, or second derivatives.
        with torch.enable_grad(), torch.autocast(device_type=features[0].device.type, enabled=False):
            probe = tuple(f.detach().float().requires_grad_(True) for f in features)
            objective, records = self.localization_terms(probe, samples)
            gradients = torch.autograd.grad(objective, probe, allow_unused=True)
        utility = []
        for feature, grad in zip(probe, gradients):
            value = torch.zeros_like(feature[:, :1]) if grad is None else (feature*grad).abs().sum(1, keepdim=True)
            value = value.detach()
            value = value/value.amax((2,3), keepdim=True).clamp_min(1e-12)
            if not value.isfinite().all():
                raise RuntimeError('Nonfinite localization sensitivity')
            utility.append(value)
        return tuple(utility), {k: v.detach() if isinstance(v, torch.Tensor) else v
                                for k, v in records.items()}
