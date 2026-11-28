"""Thermal polarity augmentations (training only; boxes and labels unchanged).

Motivation: on KAIST, pedestrians that are COLDER than their
surroundings (daytime crossover) have recall 41.5% vs 77.8% for warm ones, even when
large, and make up only 3.3% of the training boxes. On FLIR, where they are common,
there is no such gap.

ThermalBoxPolarityInversion (method): inside selected GT boxes, flips each pixel's
deviation from a PER-PIXEL background estimate B, I' = 2B - I, with feathered edges.
B is the box inpainted (OpenCV Telea) from its surroundings (box expanded by `ring`
per side), so background pixels inside the box stay put (I ~ B) and only the target's
contrast changes sign: a warm person becomes an equally contrasted cold person.
(Mirroring around a single ring mean instead leaves a bright-rectangle artifact,
which is a shortcut cue.)
ThermalGlobalInversion (control): I' = 255 - I on the whole image.
"""
import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


def soft_box_mask(h, w, box, feather):
    """Separable soft rectangle: 1 inside, linear ramp of `feather` px at the edges."""
    x0, y0, x1, y1 = box
    xs, ys = np.arange(w, dtype=np.float32)+.5, np.arange(h, dtype=np.float32)+.5
    rx = np.clip(np.minimum(xs-x0, x1-xs)/feather+.5, 0, 1)
    ry = np.clip(np.minimum(ys-y0, y1-ys)/feather+.5, 0, 1)
    return ry[:, None]*rx[None, :]


@TRANSFORMS.register_module()
class ThermalBoxPolarityInversion(BaseTransform):

    def __init__(self, prob=.5, box_prob=.5, ring=.5, feather=.15, min_size=8, labels=(0,)):
        assert 0 <= prob <= 1 and 0 <= box_prob <= 1
        self.prob, self.box_prob, self.ring, self.feather = prob, box_prob, ring, feather
        self.min_size, self.labels = min_size, tuple(labels)

    def transform(self, results):
        if np.random.rand() >= self.prob or 'gt_bboxes' not in results:
            return results
        img = results['img']
        boxes = results['gt_bboxes'].numpy() if hasattr(results['gt_bboxes'], 'numpy') else np.asarray(results['gt_bboxes'])
        labels = np.asarray(results.get('gt_bboxes_labels', np.zeros(len(boxes), int)))
        ignore = np.asarray(results.get('gt_ignore_flags', np.zeros(len(boxes), bool)), bool)
        out = img.astype(np.float32)
        h, w = img.shape[:2]
        for box, label, ign in zip(boxes, labels, ignore):
            bw, bh = box[2]-box[0], box[3]-box[1]
            if ign or int(label) not in self.labels or min(bw, bh) < self.min_size or np.random.rand() >= self.box_prob:
                continue
            X0, Y0 = int(max(0, box[0]-self.ring*bw)), int(max(0, box[1]-self.ring*bh))
            X1, Y1 = int(min(w, np.ceil(box[2]+self.ring*bw))), int(min(h, np.ceil(box[3]+self.ring*bh)))
            region = out[Y0:Y1, X0:X1]
            local = box-np.array([X0, Y0, X0, Y0], np.float32)
            hard = soft_box_mask(Y1-Y0, X1-X0, local, 1e-3) > .5
            if (~hard).sum() < 16:
                continue
            inpaint_mask = cv2.dilate(hard.astype(np.uint8), np.ones((3, 3), np.uint8))
            src = np.clip(region, 0, 255).astype(np.uint8)
            background = np.stack([cv2.inpaint(np.ascontiguousarray(src[..., c]), inpaint_mask, 3, cv2.INPAINT_TELEA)
                                   for c in range(src.shape[2])], -1).astype(np.float32)
            m = soft_box_mask(Y1-Y0, X1-X0, local, max(1., self.feather*min(bw, bh)))[..., None]
            region[:] = (1-m)*region + m*(2*background-region)
        results['img'] = np.clip(out, 0, 255).astype(img.dtype)
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(prob={self.prob}, box_prob={self.box_prob}, ring={self.ring}, feather={self.feather})'


@TRANSFORMS.register_module()
class ThermalGlobalInversion(BaseTransform):

    def __init__(self, prob=.5):
        self.prob = prob

    def transform(self, results):
        if np.random.rand() < self.prob:
            results['img'] = (255-results['img'].astype(np.int16)).astype(results['img'].dtype)
        return results
