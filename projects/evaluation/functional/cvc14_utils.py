import datetime
import time
from collections import defaultdict
import copy
import os, json
import tempfile
import copy

import numpy as np

from mmdet.datasets.api_wrappers import COCO, COCOeval
from pycocotools.cocoeval import Params
from .kaist_utils import KAIST,KAISTEval

def iou(dts, gts, pyiscrowd):
        dts = np.asarray(dts)
        gts = np.asarray(gts)
        pyiscrowd = np.asarray(pyiscrowd)
        ious = np.zeros((len(dts), len(gts)))
        for j, gt in enumerate(gts):
            gx1 = gt[0]
            gy1 = gt[1]
            gx2 = gt[0] + gt[2]
            gy2 = gt[1] + gt[3]
            garea = gt[2] * gt[3]
            for i, dt in enumerate(dts):
                dx1 = dt[0]
                dy1 = dt[1]
                dx2 = dt[0] + dt[2]
                dy2 = dt[1] + dt[3]
                darea = dt[2] * dt[3]

                unionw = min(dx2, gx2) - max(dx1, gx1)
                if unionw <= 0:
                    continue
                unionh = min(dy2, gy2) - max(dy1, gy1)
                if unionh <= 0:
                    continue
                t = unionw * unionh
                if pyiscrowd[j]:
                    unionarea = darea
                else:
                    unionarea = darea + garea - t

                ious[i, j] = float(t) / unionarea
        return ious

class CVC14Params(Params):
    """Params for KAIST evaluation api"""

    def setDetParams(self):
        self.imgIds = []
        self.catIds = []
        # np.arange causes trouble.  the data point on arange is slightly larger than the true value
        self.iouThrs = np.array([0.5])
        self.recThrs = np.linspace(
            0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1, endpoint=True
        )
        self.maxDets = [1000]
        self.useCats = 1

        # SCUT-FIR specific settings
        self.MR2Thrs = np.power(10, np.linspace(-2, 0, 9, endpoint=True))
        self.MR4Thrs = np.power(10, np.linspace(-4, 0, 9, endpoint=True))
        self.heightRng = [
            [1, 1e5**2],
            [1, 1e5**2],
            [1, 1e5**2],
            [115, 1e5**2],
            [60, 115],
            [1, 60],
        ]
        self.Reclbl = [
            "All",
            "LAMR_Day",
            "LAMR_Night",
            "Scale-near",
            "Scale-medium",
            "Scale-far",
        ]


class CVC14Eval(KAISTEval):

    def __init__(self, cocoGt=None, cocoDt=None, iouType="segm", method="Ours"):
        """
        Initialize CocoEval using coco APIs for gt and dt
        :param cocoGt: coco object with ground truth annotations
        :param cocoDt: coco object with detection results
        :return: None
        """
        super().__init__(cocoGt, cocoDt, iouType)

        self.params = CVC14Params(iouType=iouType)  # parameters
        self.method = method

    def _prepare(self, idx):
        """
        Prepare ._gts and ._dts for evaluation based on params
        :return: None
        """
        p = self.params
        if p.useCats:
            gts = self.cocoGt.loadAnns(
                self.cocoGt.getAnnIds(imgIds=p.imgIds, catIds=p.catIds)
            )
            dts = self.cocoDt.loadAnns(
                self.cocoDt.getAnnIds(imgIds=p.imgIds, catIds=p.catIds)
            )
        else:
            gts = self.cocoGt.loadAnns(self.cocoGt.getAnnIds(imgIds=p.imgIds))
            dts = self.cocoDt.loadAnns(self.cocoDt.getAnnIds(imgIds=p.imgIds))
        gts = copy.deepcopy(gts)
        # dts=copy.deepcopy(dts)
        # set ignore flag
        for gt in gts:
            gt["ignore"] = gt["ignore"] if "ignore" in gt else 0
            gt["ignore"] = (
                1
                if (
                    gt["bbox"][3] < self.params.heightRng[idx][0]
                    or gt["bbox"][3] > self.params.heightRng[idx][1]
                )
                else gt["ignore"]
            )
            # to use cocoeval
            # gt['ignore'] = 'iscrowd' in gt and gt['iscrowd']
            gt["iscrowd"] = gt["ignore"]

        self._gts = defaultdict(list)  # gt for evaluation
        self._dts = defaultdict(list)  # dt for evaluation
        for gt in gts:
            self._gts[gt["image_id"], gt["category_id"]].append(gt)
        for dt in dts:
            self._dts[dt["image_id"], dt["category_id"]].append(dt)

    def summarize(self):
        """
        Compute and display summary metrics for evaluation results.
        Note this functin can *only* be applied on the default parameter setting
        """

        def _summarize(idx, iouThr=0.5, maxDets=1000):
            p = self.params
            iStr = " {:<18} {} @[ IoU={:<9}| height={:10} ] = {:0.4f}%"
            typeStr = "(MR)"
            recStr = p.Reclbl[idx]
            iouStr = (
                "{:0.2f}:{:0.2f}".format(p.iouThrs[0], p.iouThrs[-1])
                if iouThr is None
                else "{:0.2f}".format(iouThr)
            )
            hmin, hmax = p.heightRng[idx]
            hmin = hmin if hmin > 0 else "-inf"
            hmax = hmax if hmax < 1000 else "inf"
            heightStr = "[{:}:{:}]".format(hmin, hmax)

            mind = [i for i, mDet in enumerate(p.maxDets) if mDet == maxDets]

            # dimension of precision: [TxRxKxAxM]
            s = self.eval[idx]["TP2"]
            # IoU
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]
            mrs = 1 - s[:, :, :, mind]

            if len(mrs[mrs < 2]) == 0:
                mean_s = -1
            else:
                mean_s = np.log(mrs[mrs < 2] + 1e-8)
                mean_s = np.mean(mean_s)
                mean_s = np.exp(mean_s)

            print(
                iStr.format(
                    recStr,
                    typeStr,
                    iouStr,
                    heightStr,
                    mean_s * 100,
                )
            )

            return mean_s

        def _summarizeDets():
            stats = np.zeros((6,))
            stats[0] = _summarize(0 )
            stats[1] = _summarize(1)
            stats[2] = _summarize(2)
            stats[3] = _summarize(3)
            stats[4] = _summarize(4)
            stats[5] = _summarize(5)
            return stats

        if not self.eval:
            raise Exception("Please run accumulate() first")
        self.stats = _summarizeDets()



class CVC14(COCO):

    def txt2json(self, txt):
        """
        Convert txt file to coco json format
        Arguments:
            `txt`: Path to annotation file that txt
        """
        predict_result = []
        f = open(txt, "r")
        print(f)
        lines = f.readlines()
        for line in lines:
            json_format = {}
            pred_info = [float(ll) for ll in line.split(",")]
            json_format["image_id"] = int(pred_info[0] - 1)  # image id
            json_format["category_id"] = 1  # pedestrian
            json_format["bbox"] = [
                pred_info[1],
                pred_info[2],
                pred_info[3],
                pred_info[4],
            ]  # bbox
            json_format["score"] = pred_info[5]

            predict_result.append(json_format)
        return predict_result

    def loadRes(self, resFile):
        """
        Load result file and return a result api object.
        :param   resFile (str)     : file name of result file
        :return: res (obj)         : result api object
        """

        # If resFile is a text file, convert it to json
        if type(resFile) == str and resFile.endswith(".txt"):
            anns = self.txt2json(resFile)
            _resFile = next(tempfile._get_candidate_names())
            with open(_resFile, "w") as f:
                json.dump(anns, f, indent=4)
            res = super().loadRes(_resFile)
            os.remove(_resFile)
        elif type(resFile) == str and resFile.endswith(".json") or isinstance(resFile,list):
            res = super().loadRes(resFile)
        else:
            raise Exception(
                "[Error] Exception extension : %s \n" % resFile.split(".")[-1]
            )

        return res
