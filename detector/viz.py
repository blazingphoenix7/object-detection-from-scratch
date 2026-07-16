"""Plotting utilities. Each function writes one artifact and returns its path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from torch import Tensor

from .data import DigitSceneData
from .decode import Detections, detect
from .metrics import precision_recall_curve
from .model import Detector
from .target import assign_targets

_CMAP = plt.get_cmap("tab10")


def _color(cls: int) -> tuple[float, float, float, float]:
    return _CMAP(cls % 10)


def _show(ax: plt.Axes, image: Tensor) -> None:
    ax.imshow(image[0].cpu().numpy(), cmap="gray")
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_boxes(ax: plt.Axes, dets: Detections, label_scores: bool = True) -> None:
    for box, lab, score in zip(dets.boxes, dets.labels, dets.scores, strict=True):
        x1, y1, x2, y2 = box.tolist()
        c = _color(int(lab))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=c, lw=1.8))
        text = f"{int(lab)}:{score:.2f}" if label_scores else str(int(lab))
        ax.text(x1, y1 - 1.5, text, color=c, fontsize=8, weight="bold")


def detection_gallery(
    model: Detector,
    data: DigitSceneData,
    indices: list[int],
    stride: int,
    path: Path,
    conf_threshold: float = 0.3,
) -> Path:
    n = len(indices)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, indices, strict=False):
        ax.axis("on")
        img, _, _ = data.get(i)
        det = detect(model, img[None], stride, conf_threshold=conf_threshold)[0]
        _show(ax, img)
        _draw_boxes(ax, det)
        ax.set_title(f"{det.boxes.shape[0]} detections", fontsize=10)
    fig.suptitle("Detections (colour = predicted digit class)", y=1.0, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def gt_vs_pred(model: Detector, data: DigitSceneData, indices: list[int], stride: int, path: Path) -> Path:
    n = len(indices)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6), squeeze=False)
    for j, i in enumerate(indices):
        img, gt_boxes, gt_labels = data.get(i)
        _show(axes[0, j], img)
        _draw_boxes(axes[0, j], Detections(gt_boxes, torch.ones(gt_boxes.shape[0]), gt_labels), label_scores=False)
        det = detect(model, img[None], stride, conf_threshold=0.3)[0]
        _show(axes[1, j], img)
        _draw_boxes(axes[1, j], det)
    axes[0, 0].set_ylabel("ground truth", fontsize=11)
    axes[1, 0].set_ylabel("prediction", fontsize=11)
    for ax in (axes[0, 0], axes[1, 0]):
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Ground truth vs prediction", y=1.0, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def training_curves(history: list[dict[str, float]], path: Path) -> Path:
    steps = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, color in (("total", "black"), ("obj", "#2563eb"), ("cls", "#16a34a"), ("box", "#dc2626")):
        vals = np.array([h[key] for h in history])
        k = max(1, len(vals) // 200)
        smooth = np.convolve(vals, np.ones(k) / k, mode="valid")
        ax.plot(steps[: len(smooth)], smooth, label=key, color=color, lw=1.5)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.set_title("Training losses")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def pr_curves(predictions: list[Detections], targets: list, num_classes: int, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 6))
    for c in range(num_classes):
        recall, precision = precision_recall_curve(predictions, targets, c, 0.5)
        ax.plot(recall, precision, color=_color(c), lw=1.6, label=str(c))
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall per class (IoU 0.5)")
    ax.legend(title="digit", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def ap_bars(ap_per_class: list[float | None], map50: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    vals = [0.0 if v is None else v for v in ap_per_class]
    ax.bar(range(len(vals)), vals, color=[_color(c) for c in range(len(vals))])
    ax.axhline(map50, ls="--", color="black", label=f"mAP@0.5 = {map50:.3f}")
    ax.set_xticks(range(len(vals)))
    ax.set_xlabel("digit class")
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.05)
    ax.set_title("Average precision per class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def assignment_grid(data: DigitSceneData, index: int, stride: int, path: Path) -> Path:
    img, boxes, labels = data.get(index)
    gh = gw = img.shape[-1] // stride
    at = assign_targets([(boxes, labels)], gh, gw, stride)
    fig, ax = plt.subplots(figsize=(6, 6))
    _show(ax, img)
    size = img.shape[-1]
    for k in range(0, size + 1, stride):
        ax.axhline(k - 0.5, color="#3b82f6", lw=0.4, alpha=0.5)
        ax.axvline(k - 0.5, color="#3b82f6", lw=0.4, alpha=0.5)
    pos = at.pos[0]
    for i in range(gh):
        for j in range(gw):
            if pos[i, j]:
                ax.add_patch(
                    Rectangle((j * stride - 0.5, i * stride - 0.5), stride, stride, color="#f59e0b", alpha=0.45)
                )
    _draw_boxes(ax, Detections(boxes, torch.ones(boxes.shape[0]), labels), label_scores=False)
    ax.set_title("Target assignment: GT centres -> positive cells (orange)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path
