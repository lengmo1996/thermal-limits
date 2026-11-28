"""RGB-only control for the modality analysis (analysis control, not a method).

Replaces the loaded KAIST LWIR image with its registered visible frame (3-ch BGR), so an
otherwise identical VFNet recipe sees ONLY RGB. Used with kaist_baseline (IR only) and
kaist_teacher_rgbt (RGB+IR) to ask whether the cold-pedestrian gap is information missing
from LWIR. Path mapping is shared with LoadKAISTVisiblePair.
"""
import mmcv
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS
from projects.datasets.transforms.paired_visible import kaist_visible_path


@TRANSFORMS.register_module()
class LoadKAISTVisibleOnly(BaseTransform):

    def __init__(self, videos_dir='KAIST/videos'):
        self.videos_dir = videos_dir

    def transform(self, results):
        ir = results['img']
        vis = mmcv.imread(str(kaist_visible_path(results['img_path'], self.videos_dir)), 'color')
        if vis is None or vis.shape[:2] != ir.shape[:2]:
            raise RuntimeError(f"Missing or misaligned visible frame for {results['img_path']}")
        results['img'] = vis.astype(ir.dtype)
        return results
