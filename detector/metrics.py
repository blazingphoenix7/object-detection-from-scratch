"""Mean average precision, implemented from scratch.

The standard object-detection metric. For each class, predictions across all
images are matched greedily (highest score first) to ground-truth boxes: a
prediction is a true positive if it has IoU >= threshold with an unclaimed GT of
the same class, otherwise a false positive. Precision-recall is accumulated over
the score-sorted predictions and the area under the (monotonic) PR envelope is
the average precision (VOC all-points rule). Averaging AP over classes gives mAP;
averaging that over IoU thresholds 0.5..0.95 gives the COCO metric.
"""

from __future__ import annotations

import numpy as np
import torch

from .boxes import box_iou
from .data import Target
from .decode import Detections

COCO_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))  # 0.5 .. 0.95


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the monotonic precision-recall envelope (all-points)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _class_ap(scores: list[float], matches: list[bool], n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")  # class absent from the ground truth -> excluded from mAP
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    matched = np.asarray(matches, dtype=np.float64)[order]
    tp = np.cumsum(matched)
    fp = np.cumsum(1.0 - matched)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    return _voc_ap(recall, precision)


def _mean_ignore_nan(values: list[float]) -> float:
    present = [v for v in values if not np.isnan(v)]
    return float(np.mean(present)) if present else 0.0


def precision_recall_curve(
    predictions: list[Detections],
    targets: list[Target],
    cls: int,
    iou_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (recall, precision) arrays for one class, sorted by descending score."""
    scores: list[float] = []
    matches: list[bool] = []
    n_gt = 0
    for det, (gt_boxes, gt_labels) in zip(predictions, targets, strict=True):
        gt = gt_boxes[gt_labels == cls]
        n_gt += int(gt.shape[0])
        pmask = det.labels == cls
        pb, ps = det.boxes[pmask], det.scores[pmask]
        if pb.shape[0] == 0:
            continue
        order = ps.argsort(descending=True)
        pb, ps = pb[order], ps[order]
        iou_mat = box_iou(pb, gt) if gt.shape[0] > 0 else None
        claimed = torch.zeros(gt.shape[0], dtype=torch.bool, device=gt.device)
        for k in range(pb.shape[0]):
            scores.append(float(ps[k]))
            if iou_mat is None:
                matches.append(False)
                continue
            ious = iou_mat[k].clone()
            ious[claimed] = -1.0
            best = int(ious.argmax())
            if float(ious[best]) >= iou_threshold:
                claimed[best] = True
                matches.append(True)
            else:
                matches.append(False)
    if not scores or n_gt == 0:
        return np.array([0.0]), np.array([0.0])
    sort_idx = np.argsort(-np.asarray(scores))
    matched = np.asarray(matches, dtype=np.float64)[sort_idx]
    tp = np.cumsum(matched)
    fp = np.cumsum(1.0 - matched)
    return tp / n_gt, tp / np.maximum(tp + fp, 1e-9)


def compute_map(
    predictions: list[Detections],
    targets: list[Target],
    num_classes: int,
    iou_thresholds: tuple[float, ...] = (0.5,),
) -> dict[str, object]:
    # accumulate (score, is_tp) per (threshold, class); IoU matrices computed once per image-class
    scores: dict[float, list[list[float]]] = {t: [[] for _ in range(num_classes)] for t in iou_thresholds}
    matches: dict[float, list[list[bool]]] = {t: [[] for _ in range(num_classes)] for t in iou_thresholds}
    n_gt = [0] * num_classes

    for det, (gt_boxes, gt_labels) in zip(predictions, targets, strict=True):
        for c in range(num_classes):
            gt = gt_boxes[gt_labels == c]
            n_gt[c] += int(gt.shape[0])
            pmask = det.labels == c
            pb, ps = det.boxes[pmask], det.scores[pmask]
            if pb.shape[0] == 0:
                continue
            order = ps.argsort(descending=True)
            pb, ps = pb[order], ps[order]
            iou_mat = box_iou(pb, gt) if gt.shape[0] > 0 else None
            for thr in iou_thresholds:
                claimed = torch.zeros(gt.shape[0], dtype=torch.bool, device=gt.device)
                for k in range(pb.shape[0]):
                    scores[thr][c].append(float(ps[k]))
                    if iou_mat is None:
                        matches[thr][c].append(False)
                        continue
                    ious = iou_mat[k].clone()
                    ious[claimed] = -1.0
                    best = int(ious.argmax())
                    if float(ious[best]) >= thr:
                        claimed[best] = True
                        matches[thr][c].append(True)
                    else:
                        matches[thr][c].append(False)

    per_thr = {
        thr: [_class_ap(scores[thr][c], matches[thr][c], n_gt[c]) for c in range(num_classes)]
        for thr in iou_thresholds
    }

    out: dict[str, object] = {}
    if 0.5 in iou_thresholds:
        out["mAP@0.5"] = _mean_ignore_nan(per_thr[0.5])
        out["AP@0.5_per_class"] = [None if np.isnan(v) else round(v, 4) for v in per_thr[0.5]]
    out["mAP"] = float(np.mean([_mean_ignore_nan(per_thr[thr]) for thr in iou_thresholds]))
    return out
