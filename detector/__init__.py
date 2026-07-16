"""A from-scratch single-stage anchor-free object detector, studied on
synthetic multi-digit MNIST scenes.

Public API::

    from detector import (
        DataConfig, ModelConfig, TrainConfig,
        DigitSceneData, Detector, train,
        detect, Detections, compute_map, COCO_THRESHOLDS,
        box_iou, complete_iou, nms,
    )
"""

from __future__ import annotations

from .boxes import box_iou, complete_iou, nms, xywh_to_xyxy, xyxy_to_xywh
from .config import DataConfig, ModelConfig, TrainConfig
from .data import DigitSceneData
from .decode import Detections, detect
from .loss import detection_loss, focal_bce
from .metrics import COCO_THRESHOLDS, compute_map, precision_recall_curve
from .model import Detector, Predictions, decode_boxes
from .target import AssignedTargets, assign_targets
from .training import TrainResult, train

__all__ = [
    "COCO_THRESHOLDS",
    "AssignedTargets",
    "DataConfig",
    "Detections",
    "Detector",
    "DigitSceneData",
    "ModelConfig",
    "Predictions",
    "TrainConfig",
    "TrainResult",
    "assign_targets",
    "box_iou",
    "complete_iou",
    "compute_map",
    "decode_boxes",
    "detect",
    "detection_loss",
    "focal_bce",
    "nms",
    "precision_recall_curve",
    "train",
    "xywh_to_xyxy",
    "xyxy_to_xywh",
]
