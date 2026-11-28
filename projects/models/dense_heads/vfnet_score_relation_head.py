"""Direct classifier-quality relation control; not attention or MI estimation."""
import math
import torch
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.utils import reduce_mean
from projects.models.dense_heads.vfnet_localization_drop_head import VFNetLocalizationDropHead


def bernoulli_kl(logits, target):
    """KL(target || sigmoid(logits)); entropy subtraction changes no gradient."""
    target = target.detach()
    entropy = -torch.xlogy(target, target)-torch.xlogy(1-target, 1-target)
    return F.binary_cross_entropy_with_logits(logits, target, reduction='none')-entropy


def relation_terms(logits, quality, instance_ids, mode, gap=.1):
    """All quality-separated pairs within a GT, across levels; no BG pairs."""
    if mode not in ('pair', 'point'): raise ValueError('Expected pair/point control')
    if logits.shape != quality.shape or logits.shape != instance_ids.shape: raise ValueError('Unaligned inputs')
    q = quality.detach().float().clamp(min=1e-6, max=1.)
    ids = instance_ids.detach()
    z = logits.float()
    zero = z.sum()*0
    terms, count, correct, target_sum = [], 0, zero.detach().clone(), zero.detach().clone()
    for identity in ids[ids >= 0].unique():
        select = ids == identity
        local_q, local_z = q[select], z[select]
        if len(local_q) > 45: raise ValueError('Expected ATSS top9 x five levels, one prior')
        high, low = torch.where(local_q[:, None]-local_q[None, :] > gap)
        if not len(high): continue
        h, l = local_q[high], local_q[low]
        numerator = h*(1-l)
        desired = (numerator/(numerator+(1-h)*l)).detach()
        if mode == 'pair':
            term = bernoulli_kl(local_z[high]-local_z[low], desired).mean()
        else:
            # Identical pairs/endpoint multiplicities and GT normalization;
            # only replace relation supervision with two independent targets.
            term = .5*(bernoulli_kl(local_z[high], h)+bernoulli_kl(local_z[low], l)).mean()
        terms.append(term)
        count += len(high)
        diff = (local_z[high]-local_z[low]).detach()
        correct += (diff > 0).float().sum()+.5*(diff == 0).float().sum()
        target_sum += desired.sum()
    numerator = zero + sum(terms)
    stats = zero.detach().new_tensor([float(len(terms)), float(count)])
    return numerator, torch.cat((stats, correct.reshape(1), target_sum.reshape(1)))


@MODELS.register_module()
class VFNetScoreRelationHead(VFNetLocalizationDropHead):
    """Identical parameters/forward/ATSS/VFL/GIoU; extra training-only KL."""
    def __init__(self, *args, relation_mode='pair', relation_weight=.05, relation_gap=.1, **kwargs):
        super().__init__(*args, **kwargs)
        if relation_mode not in ('pair','point') or not math.isfinite(relation_weight) or relation_weight < 0:
            raise ValueError('Invalid relation control')
        if relation_gap != .1 or self.num_classes != 1 or self.assigner.topk != 9:
            raise ValueError('Fixed single-class top9 gap.1 protocol required')
        self.relation_mode = relation_mode
        self.relation_weight = float(relation_weight)
        self.relation_gap = float(relation_gap)

    def loss_by_feat(self, cls_scores, bbox_preds, bbox_preds_refine, batch_gt_instances,
                     batch_img_metas, batch_gt_instances_ignore=None):
        if self._quality_capture is not None: raise RuntimeError('Reentrant capture')
        capture = dict(image_gt_ids=[])
        self._quality_capture = capture
        try:
            losses = super().loss_by_feat(cls_scores, bbox_preds, bbox_preds_refine,
                                         batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)
            with torch.autocast(device_type=cls_scores[0].device.type, enabled=False):
                quality = self._export_quality(bbox_preds_refine, capture, batch_gt_instances)
                z = torch.cat([s.float().reshape(-1) for s in cls_scores])
                q = torch.cat([t['iou'].reshape(-1) for t in quality])
                ids = torch.cat([t['instance_ids'].reshape(-1) for t in quality])
                numerator, stats = relation_terms(z, q, ids, self.relation_mode, self.relation_gap)
                stats = reduce_mean(stats)
                losses['loss_score_relation'] = self.relation_weight*numerator/stats[0].clamp_min(1e-6)
                losses['score_relation_instances'] = stats[0]
                losses['score_relation_pairs'] = stats[1]
                losses['score_relation_accuracy'] = stats[2]/stats[1].clamp_min(1e-6)
                losses['score_relation_target'] = stats[3]/stats[1].clamp_min(1e-6)
            return losses
        finally:
            self._quality_capture = None
