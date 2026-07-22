"""Inference: turn raw predictions into a clean list of detections.

Per cell we form a confidence = objectness x class-probability, threshold it,
then run **per-class** non-maximum suppression (two different digits may overlap,
so suppression must not merge across classes).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .boxes import nms
from .model import Detector, decode_boxes


@dataclass
class Detections:
    boxes: Tensor  # [N,4] xyxy
    scores: Tensor  # [N]
    labels: Tensor  # [N] long


@torch.no_grad()
def detect(
    model: Detector,
    images: Tensor,
    stride: int,
    conf_threshold: float = 0.3,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> list[Detections]:
    model.eval()
    preds = model(images)
    obj = torch.sigmoid(preds.obj).squeeze(1)  # [B,H,W]
    cls_prob = F.softmax(preds.cls, dim=1)  # [B,C,H,W]
    decoded = decode_boxes(preds.box, stride)  # [B,H,W,4]
    b, num_classes = preds.cls.shape[0], preds.cls.shape[1]

    results: list[Detections] = []
    for i in range(b):
        boxes = decoded[i].reshape(-1, 4)
        obj_i = obj[i].reshape(-1)
        cls_i = cls_prob[i].permute(1, 2, 0).reshape(-1, num_classes)
        cls_score, cls_id = cls_i.max(dim=1)
        conf = obj_i * cls_score

        mask = conf > conf_threshold
        boxes, conf, cls_id = boxes[mask], conf[mask], cls_id[mask]
        if boxes.numel() == 0:
            results.append(
                Detections(
                    boxes.new_empty((0, 4)),
                    conf.new_empty((0,)),
                    cls_id.new_empty((0,)),
                )
            )
            continue

        keep_all: list[Tensor] = []
        for c in cls_id.unique():
            idx = (cls_id == c).nonzero(as_tuple=True)[0]
            kept = nms(boxes[idx], conf[idx], iou_threshold)
            keep_all.append(idx[kept])
        keep = torch.cat(keep_all)
        keep = keep[conf[keep].argsort(descending=True)][:max_detections]
        results.append(Detections(boxes[keep], conf[keep], cls_id[keep]))
    return results
