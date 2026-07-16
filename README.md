# Object detection from scratch

A complete single-stage, **anchor-free object detector** built from first principles — backbone,
detection head, target assignment, the IoU family, focal + CIoU loss, non-maximum suppression,
and mean average precision, all implemented by hand. It is trained end to end **on a CPU** on
synthetic multi-digit scenes (MNIST digits scattered across a canvas), a genuine multi-class
detection problem — variable object count, scale variation, occlusion — that runs in minutes
without a GPU.

The 2D digit setting is a deliberate choice: it keeps the whole pipeline **runnable and
debuggable locally** while the machinery is identical to a real detector. Swap the dataset for
COCO and the head, assignment, losses, NMS, and mAP are unchanged.

![Detections](outputs/01_detections.png)

---

## What's implemented

| Area | What's here |
| --- | --- |
| **Data** | Procedural multi-digit scenes from MNIST with tight ink boxes + class labels |
| **Boxes** | xywh/xyxy conversions, IoU, and **GIoU/DIoU/CIoU** from scratch |
| **Model** | CNN backbone (stride 8) + **anchor-free** head: per-cell objectness, class, and box |
| **Assignment** | Centre-based GT-to-cell assignment (smaller box wins collisions) |
| **Loss** | **Focal** objectness (handles background imbalance) + cross-entropy class + **CIoU** box |
| **Inference** | Confidence = objectness x class-prob, then **per-class NMS** |
| **Evaluation** | **mAP** from scratch — VOC all-points AP, greedy matching, COCO 0.5:0.95 averaging |
| **Engineering** | Typed configs, `ruff`-clean, `mypy`-clean, **26 tests**, narrated notebook |

---

## Results

Trained for 3000 steps on CPU (a 1.3 M-parameter detector), evaluated on 500 held-out scenes:

| Metric | Score |
| --- | --- |
| **mAP@0.5** | **0.870** |
| **mAP@[.5:.95]** (COCO) | **0.701** |

Per-class AP@0.5 ranges from 0.82 to 0.92 across the ten digits — no weak class.

Average precision is balanced across all ten digit classes:

![AP per class](outputs/05_ap_per_class.png)
![Precision-recall](outputs/04_pr_curves.png)

Ground truth vs prediction:

![GT vs prediction](outputs/02_gt_vs_pred.png)

---

## How it works

**1. The data.** Each scene places 1-4 MNIST digits at random scales and positions; the ground
truth is the tight ink box and class of each digit.

**2. The model.** A small CNN downsamples the 128x128 image by 8x to a 16x16 grid. Each cell
predicts an objectness logit, a 10-way class distribution, and a box. Boxes are **anchor-free**:
a centre offset within the cell (sigmoid) plus a log-size, decoded relative to the cell — no
anchor boxes to tune.

**3. Target assignment.** Every GT box is assigned to the single grid cell containing its centre;
all other cells are background. When two centres share a cell, the smaller box wins (small objects
need the cell most).

![Assignment](outputs/06_assignment.png)

**4. The loss.** Objectness is a dense binary problem with a huge negative/positive imbalance, so
it uses **focal loss** normalised by the number of positives. Class (cross-entropy) and box
(`1 - CIoU`) are computed on positive cells only.

![Training curves](outputs/03_training_curves.png)

**5. Inference and evaluation.** Per cell, confidence is objectness x class-probability; boxes are
thresholded and passed through **per-class NMS**. Quality is measured with **mean average
precision** computed from scratch: predictions are matched greedily (highest score first) to GTs by
IoU, precision-recall is accumulated, and the area under the monotonic PR envelope is the AP.

---

## Repository layout

```
object-detection-from-scratch/
├── detector/
│   ├── config.py       # DataConfig / ModelConfig / TrainConfig
│   ├── data.py         # synthetic multi-digit MNIST scenes
│   ├── boxes.py        # xywh/xyxy, IoU/GIoU/DIoU/CIoU, NMS
│   ├── model.py        # backbone + anchor-free head, box decoding
│   ├── target.py       # centre-based GT assignment
│   ├── loss.py         # focal + cross-entropy + CIoU
│   ├── decode.py       # confidence, per-class NMS -> detections
│   ├── metrics.py      # mAP + precision-recall curves from scratch
│   ├── training.py     # training loop
│   └── viz.py          # every figure
├── experiments.py      # train, evaluate mAP, render figures into outputs/
├── notebook/           # narrated walkthrough
├── tests/              # 26 pytest tests (incl. mAP correctness)
└── outputs/            # figures, metrics, checkpoint
```

---

## Running it

```bash
pip install -r requirements.txt   # MNIST downloads automatically on first run

python experiments.py             # train + evaluate + all figures (~15-20 min CPU)
pytest                            # 26 tests
ruff check . && mypy detector     # lint + type-check
```

The narrated notebook (`notebook/object_detection_from_scratch.ipynb`) walks through the whole
pipeline and loads the trained checkpoint (or trains inline if absent).

---

## Scaling to real data (COCO)

Nothing here is digit-specific. To run on COCO: replace `DigitSceneData` with a COCO dataloader
yielding `(image, boxes_xyxy, labels)`, set `num_classes=80` and a 3-channel input, and add a small
feature-pyramid neck for multi-scale objects. The head, assignment, losses, NMS, and mAP are
unchanged. Full-scale training wants a GPU (free Colab/Kaggle).

---

## References

- Redmon et al. *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
- Tian et al. *FCOS: Fully Convolutional One-Stage Object Detection.* ICCV 2019.
- Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017.
- Zheng et al. *Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression.* AAAI 2020.
