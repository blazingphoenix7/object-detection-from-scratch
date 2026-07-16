"""The detector: a small CNN backbone and an anchor-free detection head.

The backbone downsamples a 128x128 image by a factor of 8 to a 16x16 feature
grid. The head predicts, at every grid cell, an objectness logit, a class
distribution, and a box. Boxes are **anchor-free**: each cell predicts a centre
offset within itself and a log-size, decoded relative to the cell — the modern
(FCOS/YOLO-style) formulation, with no anchor boxes to tune.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .boxes import xywh_to_xyxy
from .config import ModelConfig


class ConvBNAct(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


@dataclass
class Predictions:
    obj: Tensor  # [B,1,H,W]  objectness logits
    cls: Tensor  # [B,C,H,W]  class logits
    box: Tensor  # [B,4,H,W]  raw (tx, ty, tw, th)


class Detector(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.backbone = nn.Sequential(
            ConvBNAct(cfg.in_channels, w, 3, 1),
            ConvBNAct(w, w, 3, 2),  # /2
            ConvBNAct(w, 2 * w, 3, 2),  # /4
            ConvBNAct(2 * w, 2 * w, 3, 1),
            ConvBNAct(2 * w, 4 * w, 3, 2),  # /8
            ConvBNAct(4 * w, 4 * w, 3, 1),
        )
        self.neck = nn.Sequential(ConvBNAct(4 * w, 4 * w, 3, 1), ConvBNAct(4 * w, 4 * w, 3, 1))
        self.obj_head = nn.Conv2d(4 * w, 1, 1)
        self.cls_head = nn.Conv2d(4 * w, cfg.num_classes, 1)
        self.box_head = nn.Conv2d(4 * w, 4, 1)
        # bias objectness toward "background" at init (sparse positives -> stable start)
        assert self.obj_head.bias is not None
        self.obj_head.bias.data.fill_(-4.0)

    def forward(self, x: Tensor) -> Predictions:
        feat = self.neck(self.backbone(x))
        return Predictions(obj=self.obj_head(feat), cls=self.cls_head(feat), box=self.box_head(feat))

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def decode_boxes(box_raw: Tensor, stride: int, max_log: float = 4.0) -> Tensor:
    """Decode raw head outputs [B,4,H,W] to absolute xyxy boxes [B,H,W,4]."""
    b, _, gh, gw = box_raw.shape
    device = box_raw.device
    ys = torch.arange(gh, device=device).view(1, gh, 1).expand(b, gh, gw)
    xs = torch.arange(gw, device=device).view(1, 1, gw).expand(b, gh, gw)
    tx, ty, tw, th = box_raw[:, 0], box_raw[:, 1], box_raw[:, 2], box_raw[:, 3]
    cx = (xs + torch.sigmoid(tx)) * stride
    cy = (ys + torch.sigmoid(ty)) * stride
    w = stride * torch.exp(tw.clamp(max=max_log))
    h = stride * torch.exp(th.clamp(max=max_log))
    xywh = torch.stack([cx, cy, w, h], dim=-1)  # [B,H,W,4]
    return xywh_to_xyxy(xywh)
