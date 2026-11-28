"""Training-only spatial redundancy dropout. No learnable parameters or MI claim."""
import math

import torch
import torch.nn.functional as F
from torch import nn


METHODS = ('baseline', 'random', 'information', 'protected_random', 'proposed')


class LocalizationInfoDrop(nn.Module):
    def __init__(self, method='proposed', levels=(0, 1), rate=.1,
                 temperature=.5, gamma=1., retain_fraction=.5):
        super().__init__()
        if method not in METHODS:
            raise ValueError('Unknown dropout method')
        if not (0 <= rate < 1 and temperature > 0 and gamma > 0
                and 0 < retain_fraction <= 1):
            raise ValueError('Invalid dropout settings')
        if not all(math.isfinite(v) for v in (rate, temperature, gamma, retain_fraction)):
            raise ValueError('Nonfinite dropout settings')
        self.method, self.levels = method, tuple(levels)
        if len(set(self.levels)) != len(self.levels) or any(i < 0 for i in self.levels):
            raise ValueError('Invalid levels')
        self.rate, self.temperature = rate, temperature
        self.gamma, self.retain_fraction = gamma, retain_fraction

    @staticmethod
    def geometry(feature, samples, stride, offset=0.):
        """Valid VFNet point centers and per-GT support; tiny boxes get one site."""
        n, _, h, w = feature.shape
        yy, xx = torch.meshgrid(torch.arange(h, device=feature.device),
                                torch.arange(w, device=feature.device), indexing='ij')
        xx, yy = (xx + offset) * stride, (yy + offset) * stride
        valid = torch.zeros((n, 1, h, w), dtype=torch.bool, device=feature.device)
        supports = []
        for b, sample in enumerate(samples):
            ih, iw = sample.img_shape[:2]
            valid[b, 0] = (xx < iw) & (yy < ih)
            sites = valid[b, 0].flatten().nonzero().flatten()
            if not sites.numel():
                raise ValueError('No valid feature centers')
            boxes = sample.gt_instances.bboxes
            image_supports = []
            for box in boxes:
                inside = (valid[b, 0] & (xx >= box[0]) & (xx < box[2])
                          & (yy >= box[1]) & (yy < box[3]))
                ids = inside.flatten().nonzero().flatten()
                if not ids.numel():
                    d = ((xx.flatten()[sites]-(box[0]+box[2])/2)**2
                         + (yy.flatten()[sites]-(box[1]+box[3])/2)**2)
                    ids = sites[d.argmin()].reshape(1)
                image_supports.append(ids)
            supports.append(image_supports)
        return valid, supports

    @staticmethod
    @torch.no_grad()
    def self_information(feature, valid):
        """Eight fixed neighbors, 3x3 patch distances, per-image bandwidth.

        KDE-inspired self-information proxy, NOT Shannon entropy or semantic MI.
        Padding and wraparound are excluded from neighbor/patch statistics.
        """
        x = feature.detach().float()
        n, _, h, w = x.shape
        padded = F.pad(x, (1, 1, 1, 1))
        vp = F.pad(valid.float(), (1, 1, 1, 1))
        distances, masks = [], []
        for dy, dx in ((-1,-1), (-1,0), (-1,1), (0,-1),
                       (0,1), (1,-1), (1,0), (1,1)):
            neighbor = padded[:, :, 1+dy:1+dy+h, 1+dx:1+dx+w]
            pair = valid.float()*vp[:, :, 1+dy:1+dy+h, 1+dx:1+dx+w]
            distance = (x-neighbor).square().mean(1, keepdim=True)
            count = F.avg_pool2d(pair, 3, 1, 1)
            distance = F.avg_pool2d(distance*pair, 3, 1, 1)/count.clamp_min(1e-8)
            distances.append(distance)
            masks.append(pair)
        d, ok = torch.cat(distances, 1), torch.cat(masks, 1)
        scale = (d*ok).sum((1,2,3), keepdim=True)/ok.sum((1,2,3), keepdim=True).clamp_min(1)
        density = (torch.exp(-d/(2*scale.clamp_min(1e-8)))*ok).sum(1, keepdim=True)
        count = ok.sum(1, keepdim=True)
        density = torch.where(count > 0, density/count.clamp_min(1), torch.ones_like(density))
        return -density.clamp(1e-8, 1).log()*valid

    @torch.no_grad()
    def make_mask(self, information, utility, valid, supports, generator=None):
        """Exact unique spatial drop count; shared across channels, no rescaling.

        Protected groups reserve ceil(retain_fraction * support) highest-utility
        sites for EVERY GT (union in overlaps). Fail rather than silently change
        the requested rate if the constraints are infeasible.
        """
        if not torch.isfinite(information).all() or not torch.isfinite(utility).all():
            raise ValueError('Nonfinite mask inputs')
        mask = torch.ones_like(information)
        stats = dict(valid=0, dropped=0, support=0, support_dropped=0,
                     instances=0, erased_instances=0)
        protected = self.method in ('protected_random', 'proposed')
        for b in range(len(valid)):
            allowed = valid[b].flatten().clone()
            u = utility[b].flatten().clamp(0, 1)
            if protected:
                for ids in supports[b]:
                    keep = max(1, math.ceil(len(ids)*self.retain_fraction))
                    reserved = ids[torch.argsort(u[ids], descending=True, stable=True)[:keep]]
                    allowed[reserved] = False
            weights = torch.ones_like(u)
            if self.method in ('information', 'proposed'):
                weights *= torch.exp(-information[b].flatten()/self.temperature)
            if protected:
                weights *= (1-u).clamp_min(1e-4).pow(self.gamma)
            ids = allowed.nonzero().flatten()
            count = int(valid[b].sum())
            k = 0 if self.method == 'baseline' else math.floor(self.rate*count)
            if k > len(ids):
                raise RuntimeError('Infeasible instance protection/drop budget; do not silently lower the rate')
            if k:
                chosen = ids[torch.multinomial(weights[ids].clamp_min(1e-12), k,
                                               replacement=False, generator=generator)]
                mask[b].flatten()[chosen] = 0
            stats['valid'] += count
            stats['dropped'] += k
            for support in supports[b]:
                dropped = int((mask[b].flatten()[support] == 0).sum())
                stats['support'] += len(support)
                stats['support_dropped'] += dropped
                stats['instances'] += 1
                stats['erased_instances'] += int(dropped == len(support))
        return mask, stats

    def forward(self, features, samples, strides, utilities, offset=0., generator=None):
        if not self.training or self.method == 'baseline':
            return features, {}
        output = list(features)
        totals = {}
        for level in self.levels:
            valid, supports = self.geometry(features[level], samples, strides[level], offset)
            info = self.self_information(features[level], valid)
            mask, stats = self.make_mask(info, utilities[level], valid, supports, generator)
            output[level] = features[level]*mask.to(features[level].dtype)
            for key, value in stats.items():
                totals[key] = totals.get(key, 0)+value
        return tuple(output), totals
