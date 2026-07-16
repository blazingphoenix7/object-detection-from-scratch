"""Assemble the narrated walkthrough notebook.

Kept as a script so the notebook is reproducible and reviewable. Run
``python build_notebook.py`` to regenerate ``object_detection_from_scratch.ipynb``,
then execute it with nbconvert to embed outputs.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Object Detection from Scratch

A complete single-stage, **anchor-free** object detector built from first principles and
trained end to end on a CPU. The data is synthetic: MNIST digits scattered across a canvas
at random scales and positions, so it is a genuine multi-class detection problem (variable
object count, scale, occlusion) that trains in minutes without a GPU.

We build every piece by hand: the backbone, the detection head, target assignment, the
IoU family, the focal + CIoU loss, non-maximum suppression, and mean average precision.
""")

md("## 1. Setup")
code(r"""
import sys
from pathlib import Path

for _p in [Path.cwd(), *Path.cwd().parents]:
    if (_p / "detector" / "__init__.py").exists():
        ROOT = _p
        sys.path.insert(0, str(_p))
        break

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from detector import (
    COCO_THRESHOLDS, DataConfig, ModelConfig, TrainConfig,
    DigitSceneData, Detector, train, detect, compute_map,
    precision_recall_curve, assign_targets,
)

torch.manual_seed(0)
plt.rcParams["figure.dpi"] = 110
CMAP = plt.get_cmap("tab10")

def show(ax, img):
    ax.imshow(img[0].numpy(), cmap="gray"); ax.set_xticks([]); ax.set_yticks([])

def draw(ax, boxes, labels, scores=None):
    for k in range(len(boxes)):
        x1, y1, x2, y2 = boxes[k].tolist(); c = CMAP(int(labels[k]) % 10)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=c, lw=1.8))
        t = str(int(labels[k])) if scores is None else f"{int(labels[k])}:{scores[k]:.2f}"
        ax.text(x1, y1 - 1.5, t, color=c, fontsize=8, weight="bold")
""")

md("## 2. The data\n\nEach scene has 1-4 digits with tight ground-truth boxes and class labels.")
code(r"""
dcfg = DataConfig()
train_data = DigitSceneData(dcfg, n_scenes=2500, split="train", seed=0)
val_data = DigitSceneData(dcfg, n_scenes=400, split="test", seed=999)

rich = [i for i in range(len(val_data)) if val_data.targets[i][0].shape[0] >= 3][:4]
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, i in zip(axes, rich, strict=True):
    img, boxes, labels = val_data.get(i)
    show(ax, img); draw(ax, boxes, labels)
plt.suptitle("synthetic scenes with ground-truth boxes"); plt.tight_layout(); plt.show()
""")

md(r"""
## 3. The model

A small CNN backbone downsamples the 128x128 image by 8x to a 16x16 grid. At each cell the
head predicts an **objectness** logit, a **class** distribution, and a **box** — anchor-free,
as a centre offset within the cell plus a log-size.
""")
code(r"""
model = Detector(ModelConfig())
print(f"{model.num_parameters:,} parameters")
p = model(val_data.get(0)[0][None])
print("obj", tuple(p.obj.shape), "| cls", tuple(p.cls.shape), "| box", tuple(p.box.shape))
""")

md(r"""
## 4. Target assignment

Each GT box is assigned to the single grid cell containing its centre. Those are the
positive cells (orange); every other cell is background for the objectness loss.
""")
code(r"""
img, boxes, labels = val_data.get(rich[0])
at = assign_targets([(boxes, labels)], 16, 16, 8)
fig, ax = plt.subplots(figsize=(5.5, 5.5)); show(ax, img)
for k in range(0, 129, 8):
    ax.axhline(k - 0.5, color="#3b82f6", lw=0.4, alpha=0.5); ax.axvline(k - 0.5, color="#3b82f6", lw=0.4, alpha=0.5)
for i in range(16):
    for j in range(16):
        if at.pos[0, i, j]:
            ax.add_patch(Rectangle((j * 8 - 0.5, i * 8 - 0.5), 8, 8, color="#f59e0b", alpha=0.45))
draw(ax, boxes, labels)
ax.set_title("GT centres -> positive cells"); plt.tight_layout(); plt.show()
""")

md(r"""
## 5. Training

The loss is **focal** objectness (it handles the huge background/object imbalance) plus
cross-entropy for the class and **1 - CIoU** for the box, the last two on positive cells only.

If the checkpoint from `experiments.py` is present we load it; otherwise we train inline.
""")
code(r"""
ckpt = ROOT / "outputs" / "checkpoints" / "detector.pt"
if ckpt.exists():
    blob = torch.load(ckpt, weights_only=True)
    model = Detector(ModelConfig(**blob["model_cfg"]))
    model.load_state_dict(blob["state"]); model.eval()
    print("loaded trained checkpoint")
else:
    losses = []
    train(model, train_data, TrainConfig(steps=1200), stride=8,
          on_log=lambda s, p: losses.append(p["total"]))
    print("trained inline for 1200 steps")
""")

md("## 6. Detections\n\nRun the detector on validation scenes (objectness x class-probability, then per-class NMS):")
code(r"""
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
gal = [i for i in range(len(val_data)) if val_data.targets[i][0].shape[0] >= 2][:8]
for ax, i in zip(axes.flat, gal, strict=True):
    img, _, _ = val_data.get(i)
    d = detect(model, img[None], stride=8, conf_threshold=0.3)[0]
    show(ax, img); draw(ax, d.boxes, d.labels, d.scores)
plt.suptitle("predictions (colour = predicted digit)"); plt.tight_layout(); plt.show()
""")

md("## 7. Evaluation — mean average precision\n\nThe real metric, computed from scratch:")
code(r"""
images = torch.stack([val_data.images[i].float() / 255.0 for i in range(len(val_data))])
preds = []
for i in range(0, len(val_data), 64):
    preds.extend(detect(model, images[i:i+64], stride=8, conf_threshold=0.25))
targets = [val_data.targets[i] for i in range(len(val_data))]
m = compute_map(preds, targets, num_classes=10, iou_thresholds=COCO_THRESHOLDS)
print("mAP@0.5     :", round(float(m["mAP@0.5"]), 4))
print("mAP@[.5:.95]:", round(float(m["mAP"]), 4))

fig, ax = plt.subplots(figsize=(6, 6))
for c in range(10):
    r, pr = precision_recall_curve(preds, targets, c, 0.5)
    ax.plot(r, pr, color=CMAP(c), lw=1.5, label=str(c))
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_title("precision-recall per class (IoU 0.5)"); ax.legend(title="digit", ncol=2, fontsize=8)
ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
""")

md(r"""
## Scaling to real data (COCO)

Nothing here is specific to digits. To run on COCO: swap `DigitSceneData` for a COCO
dataloader that yields `(image, boxes_xyxy, labels)`, set `num_classes=80` and a 3-channel
input, and add a small feature-pyramid neck for multi-scale objects. The head, assignment,
losses, NMS, and mAP are unchanged. Full-scale training wants a GPU (free Colab/Kaggle);
the CPU digit setup here is what makes the whole pipeline runnable and debuggable locally.

**References:** Redmon et al. 2016 (YOLO); Tian et al. 2019 (FCOS, anchor-free);
Lin et al. 2017 (focal loss); Zheng et al. 2020 (CIoU).
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (pantelis)", "language": "python", "name": "pantelis"},
    "language_info": {"name": "python"},
}
out = Path(__file__).parent / "object_detection_from_scratch.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
