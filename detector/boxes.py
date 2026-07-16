"""Bounding-box geometry, all from scratch.

Boxes are stored as ``xyxy`` (x1, y1, x2, y2) in pixel coordinates unless a name
says otherwise. The IoU family (IoU / GIoU / DIoU / CIoU) and non-maximum
suppression are the load-bearing pieces of any detector, so they are implemented
here directly rather than pulled from torchvision.
"""

from __future__ import annotations

import torch
from torch import Tensor


def xywh_to_xyxy(b: Tensor) -> Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def xyxy_to_xywh(b: Tensor) -> Tensor:
    x1, y1, x2, y2 = b.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)


def box_area(b: Tensor) -> Tensor:
    return (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)


def box_iou(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise IoU between ``a`` [N,4] and ``b`` [M,4]; returns [N,M]."""
    area_a = box_area(a)[:, None]
    area_b = box_area(b)[None, :]
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    union = area_a + area_b - inter
    return inter / union.clamp(min=1e-7)


def complete_iou(pred: Tensor, target: Tensor, eps: float = 1e-7) -> Tensor:
    """Element-wise CIoU between matched boxes ``pred``/``target`` [N,4] xyxy.

    CIoU augments IoU with a centre-distance penalty and an aspect-ratio term,
    which gives a smoother, better-behaved regression target than plain IoU.
    """
    # intersection / union
    lt = torch.maximum(pred[:, :2], target[:, :2])
    rb = torch.minimum(pred[:, 2:], target[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=1)
    area_p, area_t = box_area(pred), box_area(target)
    union = area_p + area_t - inter + eps
    iou = inter / union

    # smallest enclosing box
    lt_c = torch.minimum(pred[:, :2], target[:, :2])
    rb_c = torch.maximum(pred[:, 2:], target[:, 2:])
    c_diag = ((rb_c - lt_c) ** 2).sum(dim=1) + eps

    # centre distance
    p_cxy = (pred[:, :2] + pred[:, 2:]) / 2
    t_cxy = (target[:, :2] + target[:, 2:]) / 2
    center_dist = ((p_cxy - t_cxy) ** 2).sum(dim=1)

    # aspect-ratio consistency
    pw, ph = (pred[:, 2] - pred[:, 0]).clamp(min=eps), (pred[:, 3] - pred[:, 1]).clamp(min=eps)
    tw, th = (target[:, 2] - target[:, 0]).clamp(min=eps), (target[:, 3] - target[:, 1]).clamp(min=eps)
    v = (4 / torch.pi**2) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    return iou - center_dist / c_diag - alpha * v


def nms(boxes: Tensor, scores: Tensor, iou_threshold: float = 0.5) -> Tensor:
    """Greedy non-maximum suppression. Returns kept indices, highest score first."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0])
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)
