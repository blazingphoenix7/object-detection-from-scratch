import numpy as np
import torch

from detector.decode import Detections
from detector.metrics import _voc_ap, compute_map, precision_recall_curve


def det(boxes, labels, scores) -> Detections:
    if len(boxes) == 0:
        return Detections(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long))
    return Detections(torch.tensor(boxes).float(), torch.tensor(scores).float(), torch.tensor(labels))


def gt(boxes, labels):
    if len(boxes) == 0:
        return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)
    return torch.tensor(boxes).float(), torch.tensor(labels)


def test_voc_ap_perfect_is_one():
    assert abs(_voc_ap(np.array([0.5, 1.0]), np.array([1.0, 1.0])) - 1.0) < 1e-9


def test_perfect_predictions_score_one():
    preds = [det([[0, 0, 10, 10]], [3], [0.9]), det([[20, 20, 40, 40]], [5], [0.8])]
    targets = [gt([[0, 0, 10, 10]], [3]), gt([[20, 20, 40, 40]], [5])]
    m = compute_map(preds, targets, num_classes=10, iou_thresholds=(0.5,))
    assert abs(float(m["mAP@0.5"]) - 1.0) < 1e-9


def test_no_predictions_score_zero():
    preds = [det([], [], []), det([], [], [])]
    targets = [gt([[0, 0, 10, 10]], [3]), gt([[20, 20, 40, 40]], [5])]
    m = compute_map(preds, targets, num_classes=10, iou_thresholds=(0.5,))
    assert float(m["mAP@0.5"]) == 0.0


def test_half_detected_scores_half():
    # one class, two GTs, only one detected -> AP = 0.5
    preds = [det([[0, 0, 10, 10]], [3], [0.9])]
    targets = [gt([[0, 0, 10, 10], [50, 50, 60, 60]], [3, 3])]
    m = compute_map(preds, targets, num_classes=10, iou_thresholds=(0.5,))
    assert abs(float(m["mAP@0.5"]) - 0.5) < 1e-6


def test_wrong_class_is_a_miss():
    preds = [det([[0, 0, 10, 10]], [4], [0.9])]  # predicts 4 where truth is 3
    targets = [gt([[0, 0, 10, 10]], [3])]
    m = compute_map(preds, targets, num_classes=10, iou_thresholds=(0.5,))
    assert float(m["mAP@0.5"]) == 0.0


def test_pr_curve_recall_monotonic():
    preds = [det([[0, 0, 10, 10], [50, 50, 60, 60]], [3, 3], [0.9, 0.7])]
    targets = [gt([[0, 0, 10, 10], [50, 50, 60, 60]], [3, 3])]
    recall, precision = precision_recall_curve(preds, targets, cls=3, iou_threshold=0.5)
    assert (np.diff(recall) >= -1e-9).all()
    assert abs(recall[-1] - 1.0) < 1e-9 and abs(precision[-1] - 1.0) < 1e-9
