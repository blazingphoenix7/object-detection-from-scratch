"""Typed configuration for the detector.

A run is fully described by (DataConfig, ModelConfig, TrainConfig); nothing is
read from globals, so experiments are reproducible and serialisable.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    """Synthetic multi-digit scene generator settings."""

    image_size: int = 128
    stride: int = 8  # backbone output stride -> grid is image_size // stride
    num_classes: int = 10
    min_digits: int = 1
    max_digits: int = 4
    min_scale: float = 0.7  # digit side = round(28 * scale)
    max_scale: float = 2.2
    max_center_overlap: float = 0.35  # reject a digit whose centre lands in an existing box beyond this IoU


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 1
    width: int = 48
    num_classes: int = 10
    stride: int = 8


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 4000
    batch_size: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-4
    obj_weight: float = 1.0
    cls_weight: float = 1.0
    box_weight: float = 5.0
    grad_clip: float = 4.0
    seed: int = 0
