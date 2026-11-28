"""Load the registered visible frame for a thermal image and stack it as channels 3:6.

Used for TRAINING the RGB-T teacher and the distilled student. The thermal-only student
is evaluated with the ordinary 3-channel pipeline, so inference never reads RGB.

KAIST layout: <root>/kaist_dataset_coco/<split>2017/setXX_VYYY_lwir_IZZZZZ.png pairs with
<root>/KAIST/videos/setXX/Visible_VYYY/IZZZZZ.png (all 7601 train / 2252 test pairs
are present). The root is derived from img_path, so the same config works with any
data root.
Stacking happens before any geometric transform, so flips, resizes and crops apply to
both modalities identically.
"""
from pathlib import Path

import mmcv
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


def kaist_visible_path(img_path, videos_dir='KAIST/videos'):
    p = Path(img_path)
    st, vid, mod, frame = p.stem.split('_')
    if mod != 'lwir':
        raise ValueError(f'Not a KAIST LWIR file name: {p.name}')
    return p.parents[1].parent/videos_dir/st/f'Visible_{vid}'/f'{frame}.png'


@TRANSFORMS.register_module()
class LoadKAISTVisiblePair(BaseTransform):
    """results['img'] (H,W,3 thermal) -> (H,W,6): thermal BGR then visible BGR."""

    def __init__(self, videos_dir='KAIST/videos'):
        self.videos_dir = videos_dir

    def transform(self, results):
        ir = results['img']
        vis = mmcv.imread(str(kaist_visible_path(results['img_path'], self.videos_dir)), 'color')
        if vis is None or vis.shape[:2] != ir.shape[:2]:
            raise RuntimeError(f"Missing or misaligned visible pair for {results['img_path']}")
        results['img'] = np.concatenate([ir, vis.astype(ir.dtype)], axis=2)
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(videos_dir={self.videos_dir!r})'
