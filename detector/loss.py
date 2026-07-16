"""The detection loss: focal objectness + cross-entropy class + CIoU box.

Objectness is a dense binary problem with a huge negative/positive imbalance
(≈256 cells, a handful of objects), so it uses **focal loss** (Lin et al., 2017)
normalised by the number of positives. Classification and box regression are
computed **only on positive cells**: cross-entropy for the digit class, and
``1 - CIoU`` for localisation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .boxes import complete_iou
from .config import TrainConfig
from .model import Predictions, decode_boxes
from .target import AssignedTargets


def focal_bce(logits: Tensor, targets: Tensor, alpha: float = 0.75, gamma: float = 2.0) -> Tensor:
    """Element-wise focal binary cross-entropy (not reduced)."""
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * (1 - p_t) ** gamma * ce


def detection_loss(
    preds: Predictions,
    at: AssignedTargets,
    stride: int,
    cfg: TrainConfig,
) -> tuple[Tensor, dict[str, float]]:
    obj_logits = preds.obj.squeeze(1)
    n_pos = at.pos.sum().clamp(min=1).float()
    obj_loss = focal_bce(obj_logits, at.obj).sum() / n_pos

    if at.pos.any():
        cls_logits = preds.cls.permute(0, 2, 3, 1)[at.pos]  # [P, C]
        cls_loss = F.cross_entropy(cls_logits, at.cls[at.pos])
        decoded = decode_boxes(preds.box, stride)  # [B,H,W,4]
        ciou = complete_iou(decoded[at.pos], at.box[at.pos])
        box_loss = (1 - ciou).mean()
    else:
        cls_loss = obj_logits.new_zeros(())
        box_loss = obj_logits.new_zeros(())

    total = cfg.obj_weight * obj_loss + cfg.cls_weight * cls_loss + cfg.box_weight * box_loss
    parts = {
        "total": float(total.detach()),
        "obj": float(obj_loss.detach()),
        "cls": float(cls_loss.detach()),
        "box": float(box_loss.detach()),
    }
    return total, parts
