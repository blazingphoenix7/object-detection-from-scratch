"""Ground-truth assignment: map GT boxes onto the prediction grid.

Each GT box is assigned to the single grid cell that contains its centre
(YOLO/FCOS-style anchor-free assignment). When two boxes land in the same cell,
the smaller one wins — small objects are the ones that most need the cell.
Everything else is a negative (background) for the objectness loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .data import Target


@dataclass
class AssignedTargets:
    obj: Tensor  # [B,H,W] in {0,1}
    cls: Tensor  # [B,H,W] long, -1 where background
    box: Tensor  # [B,H,W,4] GT xyxy where positive, 0 otherwise
    pos: Tensor  # [B,H,W] bool positive mask


def assign_targets(
    targets: list[Target],
    grid_h: int,
    grid_w: int,
    stride: int,
    device: torch.device | str = "cpu",
) -> AssignedTargets:
    b = len(targets)
    obj = torch.zeros(b, grid_h, grid_w, device=device)
    cls = torch.full((b, grid_h, grid_w), -1, dtype=torch.long, device=device)
    box = torch.zeros(b, grid_h, grid_w, 4, device=device)
    pos = torch.zeros(b, grid_h, grid_w, dtype=torch.bool, device=device)

    for bi, (boxes, labels) in enumerate(targets):
        if boxes.numel() == 0:
            continue
        boxes = boxes.to(device)
        labels = labels.to(device)
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        gj = (cx / stride).long().clamp(0, grid_w - 1)
        gi = (cy / stride).long().clamp(0, grid_h - 1)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        # assign largest first so the smallest box wins any cell collision
        for k in areas.argsort(descending=True):
            i, j = gi[k], gj[k]
            obj[bi, i, j] = 1.0
            cls[bi, i, j] = labels[k]
            box[bi, i, j] = boxes[k]
            pos[bi, i, j] = True

    return AssignedTargets(obj=obj, cls=cls, box=box, pos=pos)
