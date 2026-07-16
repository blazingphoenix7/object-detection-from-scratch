"""Training loop for the detector."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

from .config import TrainConfig
from .data import DigitSceneData
from .loss import detection_loss
from .model import Detector
from .target import assign_targets

LogFn = Callable[[int, dict[str, float]], None]


@dataclass
class TrainResult:
    model: Detector
    history: list[dict[str, float]] = field(default_factory=list)


def train(
    model: Detector,
    data: DigitSceneData,
    cfg: TrainConfig,
    stride: int,
    device: str = "cpu",
    on_log: LogFn | None = None,
) -> TrainResult:
    torch.manual_seed(cfg.seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)
    gen = torch.Generator().manual_seed(cfg.seed)

    history: list[dict[str, float]] = []
    for step in range(1, cfg.steps + 1):
        images, targets = data.sample_batch(cfg.batch_size, gen)
        images = images.to(device)
        preds = model(images)
        gh, gw = preds.obj.shape[-2:]
        at = assign_targets(targets, gh, gw, stride, device=device)
        loss, parts = detection_loss(preds, at, stride, cfg)

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        history.append(parts)
        if on_log is not None and (step % 200 == 0 or step == 1):
            on_log(step, parts)

    return TrainResult(model=model, history=history)
