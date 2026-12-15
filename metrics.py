"""Evaluation metrics for moving infrared small target detection.

The metrics follow the protocol used in the paper:

* ``IoU``  : mean per-frame pixel IoU, in percent;
* ``nIoU`` : global pixel IoU (the reported ``mIoU``), in percent;
* ``Pd``   : ratio of detected targets, using component-centroid matching,
             in percent;
* ``Fa``   : false-alarm pixels divided by all pixels;
* ``F1``   : pixel-level F1 score at threshold 0.5, in percent;
* ``AUC``  : target-level ROC-AUC, in percent.

The fixed-threshold metrics are adapted from the public evaluation protocol of
NeurSTT (Pattern Recognition, 2025).  The target-level ROC uses the maximum
score of each ground-truth component as the positive score and all background
pixels as negative scores.
"""

import numpy as np
from skimage import measure

EPS = np.spacing(1)


class _TargetROC:
    """Histogram-based target-level ROC accumulation (1000 bins by default)."""

    def __init__(self, bins=1000):
        if bins < 8:
            raise ValueError("roc_bins must be >= 8")
        self.bins = int(bins)
        self.edges = np.linspace(0.0, 1.0, self.bins + 1)
        self.pos_hist = np.zeros(self.bins, dtype=np.float64)
        self.neg_hist = np.zeros(self.bins, dtype=np.float64)
        self.n_pos = 0
        self.n_neg = 0
        self.score_min = 1.0
        self.score_max = 0.0
        self.n_scores = 0

    def _update_range(self, values):
        if values.size:
            self.score_min = min(self.score_min, float(values.min()))
            self.score_max = max(self.score_max, float(values.max()))
            self.n_scores += int(values.size)

    def update(self, prob, mask, gt_labels):
        self._update_range(prob)
        max_label = int(gt_labels.max()) if gt_labels.size else 0
        for label_id in range(1, max_label + 1):
            values = prob[gt_labels == label_id]
            if values.size:
                score = float(values.max())
                idx = int(
                    np.clip(
                        np.searchsorted(self.edges, score, side="right") - 1,
                        0,
                        self.bins - 1,
                    )
                )
                self.pos_hist[idx] += 1.0
                self.n_pos += 1
        background = prob[mask <= 0.5]
        if background.size:
            hist, _ = np.histogram(background, bins=self.edges)
            self.neg_hist += hist.astype(np.float64)
            self.n_neg += int(background.size)

    def curve(self):
        pos_counts = np.cumsum(self.pos_hist[::-1])[::-1]
        neg_counts = np.cumsum(self.neg_hist[::-1])[::-1]
        tpr = pos_counts / max(self.n_pos, 1)
        fpr = neg_counts / max(self.n_neg, 1)
        return self.edges[:-1], fpr, tpr

    def auc(self):
        if self.n_pos == 0 or self.n_neg == 0:
            return None
        if self.n_scores == 0 or self.score_max <= self.score_min:
            return 0.5
        _, fpr, tpr = self.curve()
        fpr = np.asarray(fpr, dtype=np.float64)
        tpr = np.asarray(tpr, dtype=np.float64)
        order = np.argsort(fpr, kind="mergesort")
        fpr = fpr[order]
        tpr = tpr[order]

        uniq_fpr = []
        uniq_tpr = []
        for f, t in zip(fpr, tpr):
            if uniq_fpr and abs(f - uniq_fpr[-1]) <= 1e-12:
                uniq_tpr[-1] = max(uniq_tpr[-1], float(t))
            else:
                uniq_fpr.append(float(f))
                uniq_tpr.append(float(t))
        fpr = np.asarray(uniq_fpr, dtype=np.float64)
        tpr = np.maximum.accumulate(np.asarray(uniq_tpr, dtype=np.float64))
        if fpr[0] > 0.0 or tpr[0] > 0.0:
            fpr = np.insert(fpr, 0, 0.0)
            tpr = np.insert(tpr, 0, 0.0)
        if fpr[-1] < 1.0 or tpr[-1] < 1.0:
            fpr = np.append(fpr, 1.0)
            tpr = np.append(tpr, 1.0)
        trapezoid = getattr(np, "trapezoid", None)
        if trapezoid is None:
            trapezoid = np.trapz
        return float(np.clip(trapezoid(tpr, fpr), 0.0, 1.0))


class FrameMetric:
    """Accumulates IoU / nIoU / Pd / Fa / F1 / AUC."""

    def __init__(self, match_dist=5, thresh=0.5, roc_bins=1000):
        self.match_dist = float(match_dist)
        self.thresh = float(thresh)
        self.roc_bins = int(roc_bins)
        self.reset()

    def reset(self):
        self.tps = []
        self.fps = []
        self.fns = []
        self.detected = 0
        self.total_targets = 0
        self.false_alarms = 0
        self.pixel_count = 0
        self._roc = _TargetROC(self.roc_bins)

    def update(self, pred, gt):
        """Add a block of frames.

        ``pred`` contains probabilities (B, T, H, W) or (T, H, W) and
        ``gt`` contains binary masks with the same shape.
        """
        pred_prob = pred.cpu().detach().numpy().astype(np.float64)
        pred_bin = (pred_prob > self.thresh).astype(np.int64)
        gt_np = gt.cpu().detach().numpy().astype(np.int64)
        for i in range(pred_bin.shape[0]):
            p, g = pred_bin[i], gt_np[i]
            self.tps.append(np.sum(p * (p == g) * (g == 1)))
            self.fps.append(np.sum(p * (p != g)))
            self.fns.append(np.sum((p == 0) * (g == 1)))
            self.pixel_count += p.size

            p_lab = measure.label(p, connectivity=2)
            g_lab = measure.label(g, connectivity=2)
            p_props = measure.regionprops(p_lab)
            g_props = measure.regionprops(g_lab)
            self.total_targets += len(g_props)
            for gprop in g_props:
                g_c = np.array(gprop.centroid)
                for j, pprop in enumerate(p_props):
                    if np.linalg.norm(np.array(pprop.centroid) - g_c) < self.match_dist:
                        self.detected += 1
                        p_props.pop(j)
                        break
            for pprop in p_props:
                self.false_alarms += pprop.area
            self._roc.update(pred_prob[i], g, g_lab)

    def get(self):
        tps, fps, fns = (
            np.asarray(x, dtype=np.float64) for x in (self.tps, self.fps, self.fns)
        )
        iou = np.mean(tps / (tps + fps + fns + EPS)) * 100
        niou = tps.sum() / (tps.sum() + fps.sum() + fns.sum() + EPS) * 100
        pd = self.detected / (self.total_targets + EPS) * 100
        fa = self.false_alarms / (self.pixel_count + EPS)
        return iou, niou, pd, fa

    def get_auc(self):
        auc = self._roc.auc()
        return None if auc is None else float(auc * 100.0)

    def summary(self):
        iou, niou, pd, fa = self.get()
        auc = self.get_auc()
        return {
            "IoU": round(float(iou), 6),
            "nIoU": round(float(niou), 6),
            "mIoU": round(float(niou), 6),
            "Pd": round(float(pd), 6),
            "Fa": float(fa),
            "Fa_per_1e6": float(fa * 1e6),
            "AUC": round(auc, 6) if auc is not None else None,
            "frames": len(self.tps),
            "targets": int(self.total_targets),
            "detected_targets": int(self.detected),
            "false_alarm_pixels": int(self.false_alarms),
            "pixels": int(self.pixel_count),
        }


class PixelF1Metric:
    """Pixel-level precision, recall, and F1 at a fixed threshold.

    This follows the evaluation protocol used for the reported F1, where
    overlapping probability maps are cast to float32 before thresholding.
    """

    def __init__(self, thresh=0.5):
        self.thresh = float(thresh)
        self.tp = 0
        self.fp = 0
        self.fn = 0

    def update(self, pred, gt):
        pred_bin = pred.cpu().detach().numpy() > self.thresh
        gt_bin = gt.cpu().detach().numpy() > 0.5
        self.tp += int(np.sum(pred_bin & gt_bin))
        self.fp += int(np.sum(pred_bin & ~gt_bin))
        self.fn += int(np.sum(~pred_bin & gt_bin))

    def summary(self):
        precision = self.tp / (self.tp + self.fp + EPS)
        recall = self.tp / (self.tp + self.fn + EPS)
        f1 = 2 * precision * recall / (precision + recall + EPS)
        return {
            "F1": round(float(f1 * 100.0), 6),
            "precision": float(precision * 100.0),
            "recall": float(recall * 100.0),
        }
