# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import tempfile
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Union, Iterator

from mmdet.evaluation import CocoMetric
from mmengine.fileio import get_local_path, load
from mmengine.logging import MMLogger

from mmdet.registry import METRICS
import pickle
from ..functional import KAIST, KAISTEval


# Official KAIST protocol: test sets 06-08 are day, 09-11 night
# (training sets 00-02 day, 03-05 night).
KAIST_DAY_SETS = {'set00', 'set01', 'set02', 'set06', 'set07', 'set08'}
KAIST_NIGHT_SETS = {'set03', 'set04', 'set05', 'set09', 'set10', 'set11'}


def split_day_night(coco_api, img_ids):
    """Split image ids by the KAIST set name in each file name, not by order."""
    day, night = [], []
    for img_id in img_ids:
        name = osp.basename(coco_api.imgs[img_id]['file_name'])
        set_name = name.split('_', 1)[0].lower()
        if set_name in KAIST_DAY_SETS:
            day.append(img_id)
        elif set_name in KAIST_NIGHT_SETS:
            night.append(img_id)
        else:
            raise ValueError(f'Cannot determine KAIST day/night set from {name!r}')
    return day, night


@METRICS.register_module()
class KAISTMetric(CocoMetric):

    default_prefix: Optional[str] = None

    def __init__(
        self,
        ann_file: Optional[str] = None,
        metric: Union[str, List[str]] = "bbox",
        classwise: bool = False,
        proposal_nums: Sequence[int] = (1000,),
        iou_thrs: Optional[Union[float, Sequence[float]]] = 0.5,
        metric_items: Optional[Sequence[str]] = None,
        format_only: bool = False,
        outfile_prefix: Optional[str] = None,
        file_client_args: dict = None,
        backend_args: dict = None,
        collect_device: str = "cpu",
        prefix: Optional[str] = None,
        sort_categories: bool = False,
        use_mp_eval: bool = False,
    ) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        # coco evaluation metrics
        self.metrics = metric if isinstance(metric, list) else [metric]
        allowed_metrics = ["bbox", "segm", "proposal", "proposal_fast"]
        for metric in self.metrics:
            if metric not in allowed_metrics:
                raise KeyError(
                    "metric should be one of 'bbox', 'segm', 'proposal', "
                    f"'proposal_fast', but got {metric}."
                )

        # do class wise evaluation, default False
        self.classwise = classwise

        self.metric_items = metric_items
        self.format_only = format_only
        if self.format_only:
            assert outfile_prefix is not None, "outfile_prefix must be not"
            "None when format_only is True, otherwise the result files will"
            "be saved to a temp directory which will be cleaned up at the end."

        self.outfile_prefix = outfile_prefix

        self.backend_args = backend_args
        if file_client_args is not None:
            raise RuntimeError(
                "The `file_client_args` is deprecated, "
                "please use `backend_args` instead, please refer to"
                "https://github.com/open-mmlab/mmdetection/blob/main/configs/_base_/datasets/coco_detection.py"  # noqa: E501
            )

        # if ann_file is not specified,
        # initialize coco api with the converted dataset
        if ann_file is not None:
            with get_local_path(ann_file, backend_args=self.backend_args) as local_path:
                self._coco_api = KAIST(local_path)
                if sort_categories:
                    # 'categories' list in objects365_train.json and
                    # objects365_val.json is inconsistent, need sort
                    # list(or dict) before get cat_ids.
                    cats = self._coco_api.cats
                    sorted_cats = {i: cats[i] for i in sorted(cats)}
                    self._coco_api.cats = sorted_cats
                    categories = self._coco_api.dataset["categories"]
                    sorted_categories = sorted(categories, key=lambda i: i["id"])
                    self._coco_api.dataset["categories"] = sorted_categories
        else:
            self._coco_api = None

        # handle dataset lazy init
        self.cat_ids = None
        self.img_ids = None

    def compute_metrics(self, results: list) -> Dict[str, float]:
        """Compute the metrics from processed results.

        Args:
            results (list): The processed results of each batch.

        Returns:
            Dict[str, float]: The computed metrics. The keys are the names of
            the metrics, and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()
        # with open("results.pkl", "rb") as file:
        #     results = pickle.load(file)
        # split gt and prediction list
        gts, preds = zip(*results)

        tmp_dir = None
        if self.outfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            outfile_prefix = osp.join(tmp_dir.name, "results")
        else:
            outfile_prefix = self.outfile_prefix

        if self._coco_api is None:
            # use converted gt json file to initialize coco api
            logger.info("Converting ground truth to coco format...")
            coco_json_path = self.gt_to_coco_json(
                gt_dicts=gts, outfile_prefix=outfile_prefix
            )
            self._coco_api = KAIST(coco_json_path)

        # handle lazy init
        if self.cat_ids is None:
            self.cat_ids = self._coco_api.get_cat_ids(
                cat_names=self.dataset_meta["classes"]
            )
        if self.img_ids is None:
            self.img_ids = self._coco_api.get_img_ids()

        # convert predictions to coco format and dump to json file
        result_files = self.results2json(preds, outfile_prefix)

        eval_results = OrderedDict()
        if self.format_only:
            logger.info("results are saved in " f"{osp.dirname(outfile_prefix)}")
            return eval_results

        for metric in self.metrics:
            logger.info(f"Evaluating {metric}...")

            # TODO: May refactor fast_eval_recall to an independent metric?
            # fast eval recall
            if metric == "proposal_fast":
                ar = self.fast_eval_recall(
                    preds, self.proposal_nums, self.iou_thrs, logger=logger
                )
                log_msg = []
                for i, num in enumerate(self.proposal_nums):
                    eval_results[f"AR@{num}"] = ar[i]
                    log_msg.append(f"\nAR@{num}\t{ar[i]:.4f}")
                log_msg = "".join(log_msg)
                logger.info(log_msg)
                continue

            # evaluate proposal, bbox and segm
            iou_type = "bbox" if metric == "proposal" else metric
            predictions = load(result_files[metric])
            coco_dt = self._coco_api.loadRes(predictions)
            # coco_dt = self._coco_api.loadRes(
            #     "projects/state_of_arts/ACF_result.txt"
            # )

            coco_eval = KAISTEval(self._coco_api, coco_dt, iou_type)

            coco_eval.params.catIds = self.cat_ids
            coco_eval.params.allImgIds = self.img_ids
            day_ids, night_ids = split_day_night(self._coco_api, self.img_ids)
            coco_eval.params.dayImgIds = day_ids
            coco_eval.params.nightImgIds = night_ids
            # coco_eval.params.maxDets = list(self.proposal_nums)
            # coco_eval.params.iouThrs = np.array([self.iou_thrs])

            # mapping of cocoEval.stats
            coco_metric_names = {
                "LAMR_All": 0,
                "LAMR_Day": 1,
                "LAMR_Night": 2,
                "LAMR_Reasonable_all": 3,
                "LAMR_Reasonable_day": 4,
                "LAMR_Reasonable_night": 5,
                "LAMR_Scale_near": 6,
                "LAMR_Scale_medium": 7,
                "LAMR_Scale_far": 8,
                "LAMR_Occlusion_none": 9,
                "LAMR_Occlusion_partial": 10,
                "LAMR_Occlusion_heavy": 11,
            }
            metric_items = self.metric_items
            if metric_items is not None:
                for metric_item in metric_items:
                    if metric_item not in coco_metric_names:
                        raise KeyError(f'metric item "{metric_item}" is not supported')

            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            # coco_eval.draw_figures()

            if metric_items is None:
                metric_items = [
                    "LAMR_All",
                    "LAMR_Day",
                    "LAMR_Night",
                    "LAMR_Reasonable_all",
                    "LAMR_Reasonable_day",
                    "LAMR_Reasonable_night",
                    "LAMR_Scale_near",
                    "LAMR_Scale_medium",
                    "LAMR_Scale_far",
                    "LAMR_Occlusion_none",
                    "LAMR_Occlusion_partial",
                    "LAMR_Occlusion_heavy",
                ]

            for metric_item in metric_items:
                key = f"{metric}_{metric_item}"
                val = coco_eval.stats[coco_metric_names[metric_item]]
                eval_results[key] = float(f"{round(val, 4)}")
            eval_results['graph_results'] = coco_eval.eval

            lamr = coco_eval.stats[:12]
            logger.info(
                f"{metric}_LAMR_copypaste: {lamr[0]:.4f} "
                f"{lamr[1]:.4f} {lamr[2]:.4f} {lamr[3]:.4f} "
                f"{lamr[4]:.4f} {lamr[5]:.4f} {lamr[6]:.4f} "
                f"{lamr[7]:.4f} {lamr[8]:.4f} {lamr[9]:.4f} "
                f"{lamr[10]:.4f} {lamr[11]:.4f}"
            )

        if tmp_dir is not None:
            tmp_dir.cleanup()
        return eval_results
