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

class KAISTParams(Params):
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

        # KAIST specific settings
        self.MR2Thrs = np.power(10, np.linspace(-2, 0, 9, endpoint=True))
        self.MR4Thrs = np.power(10, np.linspace(-4, 0, 9, endpoint=True))
        self.heightRng = [
            [1**2, 1e5**2],
            [1**2, 1e5**2],
            [1**2, 1e5**2],
            [55, 1e5**2],
            [55, 1e5**2],
            [55, 1e5**2],
            [115, 1e5**2],
            [45, 115],
            [1**2, 45],
            [1**2, 1e5**2],
            [1**2, 1e5**2],
            [1**2, 1e5**2],
        ]

        self.occRng = [
            [0, 1, 2],
            [0, 1, 2],
            [0, 1, 2],
            [0, 1],
            [0, 1],
            [0, 1],
            [0],
            [0],
            [0],
            [0],
            [1],
            [2],
        ]
        self.Reclbl = [
            "All",
            "All-day",
            "All-night",
            "Reasonable-all",
            "Reasonable-day",
            "Reasonable-night",
            "Scale-near",
            "Scale-medium",
            "Scale-far",
            "Occlusion-none",
            "Occlusion-partial",
            "Occlusion-heavy",
        ]
        self.bndRng = [5, 5, 635, 507]  # discard bbs outside this pixel range


class KAISTEval(COCOeval):

    def __init__(self, cocoGt=None, cocoDt=None, iouType="segm", method="Ours"):
        """
        Initialize CocoEval using coco APIs for gt and dt
        :param cocoGt: coco object with ground truth annotations
        :param cocoDt: coco object with detection results
        :return: None
        """
        super().__init__(cocoGt, cocoDt, iouType)

        self.params = KAISTParams(iouType=iouType)  # parameters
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
            gbox = gt["bbox"]
            gt["ignore"] = (
                1
                if (
                    gt["bbox"][3] < self.params.heightRng[idx][0]
                    or gt["bbox"][3] > self.params.heightRng[idx][1]
                )
                or gt["occlusion"] not in self.params.occRng[idx]
                or gbox[0] < self.params.bndRng[0]
                or gbox[1] < self.params.bndRng[1]
                or gbox[0] + gbox[2] > self.params.bndRng[2]
                or gbox[1] + gbox[3] > self.params.bndRng[3]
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
        # self.evalImgs = defaultdict(list)   # per-image per-category evaluation results

    def evaluate(self):
        """
        Run per image evaluation on given images and store results (a list of dict) in self.evalImgs
        :return: None
        """
        tic = time.time()
        print("Running per image evaluation...")
        p = self.params
        # add backward compatibility if useSegm is specified in params
        if not p.useSegm is None:
            p.iouType = "segm" if p.useSegm == 1 else "bbox"
            print(
                "useSegm (deprecated) is not None. Running {} evaluation".format(
                    p.iouType
                )
            )
        print("Evaluate annotation type *{}*".format(p.iouType))
        self._paramsEval = []
        self.evalImgs = []
        for i, lbl in enumerate(p.Reclbl):
            if "day" in lbl.lower():
                p.imgIds = list(np.unique(p.dayImgIds))
            elif "night" in lbl.lower():
                p.imgIds = list(np.unique(p.nightImgIds))
            else:
                p.imgIds = list(np.unique(p.allImgIds))
            if p.useCats:
                p.catIds = list(np.unique(p.catIds))
            p.maxDets = sorted(p.maxDets)
            self.params = p
            self._prepare(i)
            # loop through images, area range, max detection number
            catIds = p.catIds if p.useCats else [-1]

            computeIoU = self.computeIoU
            self.ious = {
                (imgId, catId): computeIoU(imgId, catId)
                for imgId in p.imgIds
                for catId in catIds
            }

            evaluateImg = self.evaluateImg
            maxDet = p.maxDets[-1]
            evalImgs = defaultdict(list)
            evalImgs = [
                evaluateImg(imgId, catId, maxDet)
                for catId in catIds
                for imgId in p.imgIds
            ]
            self.evalImgs.append(evalImgs)

            self._paramsEval.append(copy.deepcopy(self.params))
        toc = time.time()
        print("DONE (t={:0.2f}s).".format(toc - tic))

    def computeIoU(self, imgId, catId):
        p = self.params
        if p.useCats:
            gt = self._gts[imgId, catId]
            dt = self._dts[imgId, catId]
        else:
            gt = [_ for cId in p.catIds for _ in self._gts[imgId, cId]]
            dt = [_ for cId in p.catIds for _ in self._dts[imgId, cId]]
        if len(gt) == 0 and len(dt) == 0:
            return []
        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in inds]
        if len(dt) > p.maxDets[-1]:
            dt = dt[0 : p.maxDets[-1]]

        if p.iouType == "segm":
            g = [g["segmentation"] for g in gt]
            d = [d["segmentation"] for d in dt]
        elif p.iouType == "bbox":
            g = [g["bbox"] for g in gt]
            d = [d["bbox"] for d in dt]
        else:
            raise Exception("unknown iouType for iou computation")

        # compute iou between each dt and gt region
        iscrowd = [int(o["ignore"]) for o in gt]
        ious = iou(d, g, iscrowd)
        return ious


    def evaluateImg(self, imgId, catId, maxDet):
        """
        perform evaluation for single category and image
        :return: dict (single image results)
        """
        p = self.params
        if p.useCats:
            gt = self._gts[imgId, catId]
            dt = self._dts[imgId, catId]
        else:
            gt = [_ for cId in p.catIds for _ in self._gts[imgId, cId]]
            dt = [_ for cId in p.catIds for _ in self._dts[imgId, cId]]
        if len(gt) == 0 and len(dt) == 0:
            return None

        for g in gt:
            if g["ignore"]:
                g["_ignore"] = 1
            else:
                g["_ignore"] = 0

        # sort dt highest score first, sort gt ignore last
        gtind = np.argsort([g["_ignore"] for g in gt], kind="mergesort")
        gt = [gt[i] for i in gtind]
        dtind = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in dtind[0:maxDet]]
        # load computed ious
        ious = (
            self.ious[imgId, catId][dtind, :]
            if len(self.ious[imgId, catId]) > 0
            else self.ious[imgId, catId]
        )
        ious = ious[:, gtind]

        T = len(p.iouThrs)
        G = len(gt)
        D = len(dt)
        gtm = np.zeros((T, G))
        dtm = np.zeros((T, D))
        gtIg = np.array([g["_ignore"] for g in gt])
        dtIg = np.zeros((T, D))
        if not len(ious) == 0:
            for tind, t in enumerate(p.iouThrs):
                for dind, d in enumerate(dt):
                    # information about best match so far (m=-1 -> unmatched)
                    iou = min([t, 1 - 1e-10])
                    bstg = -2
                    bstm = -2
                    for gind, g in enumerate(gt):
                        # if this gt already matched, and not a crowd, continue
                        if gtm[tind, gind] > 0:
                            continue
                        # if dt matched to reg gt, and on ignore gt, stop
                        if bstm != -2 and gtIg[gind] == 1:
                            break
                        # continue to next gt unless better match made
                        if ious[dind, gind] < iou:
                            continue
                        # if match successful and best so far, store appropriately
                        iou = ious[dind, gind]
                        bstg = gind
                        if gtIg[gind] == 0:
                            bstm = 1
                        else:
                            bstm = -1

                    # if match made store id of match for both dt and gt
                    if bstg == -2:
                        continue
                    dtIg[tind, dind] = gtIg[bstg]
                    dtm[tind, dind] = gt[bstg]["id"]
                    if bstm == 1:
                        gtm[tind, bstg] = d["id"]

        return {
            "image_id": imgId,
            "category_id": catId,
            "maxDet": maxDet,
            "dtIds": [d["id"] for d in dt],
            "gtIds": [g["id"] for g in gt],
            "dtMatches": dtm,
            "gtMatches": gtm,
            "dtScores": [d["score"] for d in dt],
            "gtIgnore": gtIg,
            "dtIgnore": dtIg,
        }

    def accumulate(self, p=None):
        """
        Accumulate per image evaluation results and store the result in self.eval
        :param p: input params for evaluation
        :return: None
        """
        print("Accumulating evaluation results...")
        tic = time.time()
        if not self.evalImgs:
            print("Please run evaluate() first")
        # allows input customized parameters
        self.eval = []
        for idx in range(len(self._paramsEval)):
            if p is None:
                p = self._paramsEval[idx]
            p.catIds = p.catIds if p.useCats == 1 else [-1]
            T = len(p.iouThrs)
            R2 = len(p.MR2Thrs)
            R4 = len(p.MR2Thrs)
            # R = len(p.fppiThrs)
            K = len(p.catIds) if p.useCats else 1
            M = len(p.maxDets)
            ys2 = -np.ones((T, R2, K, M))  # -1 for the precision of absent categories
            ys4 = -np.ones((T, R4, K, M))  # -1 for the precision of absent categories

            fppi = []
            miss_rate = []

            # create dictionary for future indexing
            _pe = self._paramsEval[idx]
            # catIds = [1]                    # _pe.catIds if _pe.useCats else [-1]
            catIds = [1]  # _pe.catIds if _pe.useCats else [-1]
            setK = set(catIds)
            setM = set(_pe.maxDets)
            # get inds to evaluate
            k_list = [n for n, k in enumerate(p.catIds) if k in setK]
            m_list = [m for n, m in enumerate(p.maxDets) if m in setM]
            I0 = len(_pe.imgIds)
            # retrieve E at each category, area range, and max number of detections
            for k, k0 in enumerate(k_list):
                Nk = k0 * I0
                for m, maxDet in enumerate(m_list):
                    E = [self.evalImgs[idx][Nk + i] for i in range(I0)]
                    E = [e for e in E if e is not None]
                    if len(E) == 0:
                        continue

                    dtScores = np.concatenate([e["dtScores"][0:maxDet] for e in E])

                    # different sorting method generates slightly different results.
                    # mergesort is used to be consistent as Matlab implementation.

                    inds = np.argsort(-dtScores, kind="mergesort")

                    dtm = np.concatenate(
                        [e["dtMatches"][:, 0:maxDet] for e in E], axis=1
                    )[:, inds]
                    dtIg = np.concatenate(
                        [e["dtIgnore"][:, 0:maxDet] for e in E], axis=1
                    )[:, inds]
                    gtIg = np.concatenate([e["gtIgnore"] for e in E])
                    npig = np.count_nonzero(gtIg == 0)
                    if npig == 0:
                        continue
                    tps = np.logical_and(dtm, np.logical_not(dtIg))
                    fps = np.logical_and(np.logical_not(dtm), np.logical_not(dtIg))
                    # inds = np.where(dtIg == 0)[1]
                    # tps = tps[:, inds]
                    # fps = fps[:, inds]

                    tp_sum = np.cumsum(tps, axis=1).astype(dtype=np.float64)
                    fp_sum = np.cumsum(fps, axis=1).astype(dtype=np.float64)

                    for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
                        tp = np.array(tp)
                        fppi = np.array(fp) / I0
                        nd = len(tp)
                        recall = tp / npig
                        miss_rate = 1 - recall
                        q2 = np.zeros((R2,))
                        q4 = np.zeros((R4,))

                        # numpy is slow without cython optimization for accessing elements
                        # use python array gets significant speed improvement
                        recall = recall.tolist()
                        q2 = q2.tolist()
                        q4 = q4.tolist()

                        for i in range(nd - 1, 0, -1):
                            if recall[i] < recall[i - 1]:
                                recall[i - 1] = recall[i]

                        inds2 = np.searchsorted(fppi, p.MR2Thrs, side="right") - 1
                        inds4 = np.searchsorted(fppi, p.MR4Thrs, side="right") - 1
                        try:
                            for ri, pi in enumerate(inds2):
                                q2[ri] = recall[pi]
                            for ri, pi in enumerate(inds4):
                                q4[ri] = recall[pi]
                        except Exception:
                            pass
                        ys2[t, :, k, m] = np.array(q2)
                        ys4[t, :, k, m] = np.array(q4)
            eval_dict = {
                "params": p,
                "counts2": [T, R2, K, M],
                "counts4": [T, R4, K, M],
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "TP2": ys2,
                "TP4": ys4,
                "fppi": fppi,
                "miss_rate": miss_rate,
            }
            self.eval.append(eval_dict)
        toc = time.time()
        print("DONE (t={:0.2f}s).".format(toc - tic))

    def summarize(self):
        """
        Compute and display summary metrics for evaluation results.
        Note this functin can *only* be applied on the default parameter setting
        """

        def _summarize(idx, iouThr=0.5, diurnalStr="all", occlStr="none", maxDets=1000):
            p = self.params
            iStr = " {:<18} {} @[ IoU={:<9}| diurnal= {:6} | height={:10} | occlusion={:12} ] = {:0.4f}%"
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
                    diurnalStr,
                    heightStr,
                    occlStr,
                    mean_s * 100,
                )
            )

            return mean_s

        def _summarizeDets():
            stats = np.zeros((12,))
            stats[0] = _summarize(0, diurnalStr="all", occlStr="all")
            stats[1] = _summarize(1, diurnalStr="day", occlStr="all")
            stats[2] = _summarize(2, diurnalStr="night", occlStr="all")
            stats[3] = _summarize(3, diurnalStr="all", occlStr="except heavy")
            stats[4] = _summarize(4, diurnalStr="day", occlStr="except heavy")
            stats[5] = _summarize(5, diurnalStr="night", occlStr="except heavy")
            stats[6] = _summarize(6, diurnalStr="all", occlStr="none")
            stats[7] = _summarize(7, diurnalStr="all", occlStr="none")
            stats[8] = _summarize(8, diurnalStr="all", occlStr="none")
            stats[9] = _summarize(9, diurnalStr="all", occlStr="none")
            stats[10] = _summarize(10, diurnalStr="all", occlStr="partial")
            stats[11] = _summarize(11, diurnalStr="all", occlStr="heavy")
            return stats

        if not self.eval:
            raise Exception("Please run accumulate() first")
        self.stats = _summarizeDets()



class KAIST(COCO):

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
