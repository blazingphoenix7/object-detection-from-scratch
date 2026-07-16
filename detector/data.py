"""Synthetic multi-digit detection scenes built from MNIST.

Each scene is a canvas with 1-4 MNIST digits placed at random positions and
scales; the ground truth is the tight ink bounding box of each digit plus its
class (0-9). This is a genuine multi-class detection problem — variable object
count, scale variation, occlusion — that is small enough to train end to end on
a CPU in minutes.

Scenes are pre-generated once (as uint8 to keep memory small) and then sampled
in batches, which keeps the training loop fast without sacrificing variety.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Generator, Tensor
from torchvision import datasets

from .boxes import box_iou
from .config import DataConfig

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data"
Target = tuple[Tensor, Tensor]  # (boxes [N,4] xyxy float, labels [N] long)


def _ink_bbox(digit: Tensor, thresh: float = 0.1) -> tuple[int, int, int, int] | None:
    """Tight bounding box of the non-background pixels of a [h,w] digit."""
    ys, xs = torch.where(digit > thresh)
    if ys.numel() == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _make_scene(images: Tensor, labels: Tensor, cfg: DataConfig, g: Generator) -> tuple[Tensor, Tensor, Tensor]:
    size = cfg.image_size
    canvas = torch.zeros(size, size)
    boxes: list[Tensor] = []
    classes: list[int] = []
    placed = torch.zeros(0, 4)

    n = int(torch.randint(cfg.min_digits, cfg.max_digits + 1, (1,), generator=g))
    for _ in range(n):
        for _attempt in range(12):
            idx = int(torch.randint(0, images.shape[0], (1,), generator=g))
            digit = images[idx].float() / 255.0
            scale = cfg.min_scale + (cfg.max_scale - cfg.min_scale) * float(torch.rand(1, generator=g))
            side = max(8, round(28 * scale))
            if side > size:
                continue
            resized = F.interpolate(digit[None, None], size=(side, side), mode="bilinear", align_corners=False)[0, 0]
            ink = _ink_bbox(resized)
            if ink is None or ink[2] - ink[0] < 3 or ink[3] - ink[1] < 3:
                continue
            px = int(torch.randint(0, size - side + 1, (1,), generator=g))
            py = int(torch.randint(0, size - side + 1, (1,), generator=g))
            gt = torch.tensor([px + ink[0], py + ink[1], px + ink[2], py + ink[3]], dtype=torch.float32)
            if placed.shape[0] > 0 and float(box_iou(gt[None], placed)[0].max()) > cfg.max_center_overlap:
                continue
            region = canvas[py : py + side, px : px + side]
            canvas[py : py + side, px : px + side] = torch.maximum(region, resized)
            boxes.append(gt)
            classes.append(int(labels[idx]))
            placed = torch.cat([placed, gt[None]], dim=0)
            break

    image_u8 = (canvas.clamp(0, 1) * 255).to(torch.uint8)[None]  # [1,H,W]
    if boxes:
        return image_u8, torch.stack(boxes), torch.tensor(classes, dtype=torch.long)
    return image_u8, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)


class DigitSceneData:
    """A pre-generated pool of detection scenes with batch sampling."""

    def __init__(
        self,
        cfg: DataConfig,
        n_scenes: int,
        split: str = "train",
        seed: int = 0,
        root: Path = DEFAULT_ROOT,
    ) -> None:
        self.cfg = cfg
        mnist = datasets.MNIST(root=str(root), train=(split == "train"), download=True)
        self.digits = mnist.data  # uint8 [N,28,28]
        self.digit_labels = mnist.targets  # [N]
        g = torch.Generator().manual_seed(seed)
        self.images: list[Tensor] = []
        self.targets: list[Target] = []
        for _ in range(n_scenes):
            img, boxes, labels = _make_scene(self.digits, self.digit_labels, cfg, g)
            self.images.append(img)
            self.targets.append((boxes, labels))

    def __len__(self) -> int:
        return len(self.images)

    def get(self, i: int) -> tuple[Tensor, Tensor, Tensor]:
        img = self.images[i].float() / 255.0
        boxes, labels = self.targets[i]
        return img, boxes, labels

    def sample_batch(self, batch_size: int, generator: Generator) -> tuple[Tensor, list[Target]]:
        idx = torch.randint(0, len(self), (batch_size,), generator=generator)
        images = torch.stack([self.images[int(i)] for i in idx]).float() / 255.0
        targets = [self.targets[int(i)] for i in idx]
        return images, targets
