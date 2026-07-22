# object detection from scratch, on a problem I can debug

This started as an attempt to understand everything between "a CNN emits some
numbers" and an actual detection metric. I used MNIST digits on 128x128 canvases
because a bad assignment or decoded box is immediately visible, and a full run
does not require a GPU.

The model is a small single-stage detector with one stride-8 feature map. Each
cell predicts objectness, a digit class, and one box. Target assignment, focal
loss, CIoU, NMS, precision/recall matching, and AP are implemented in this repo.

![some held-out scenes](outputs/01_detections.png)

It is a useful detector exercise. It is not a small COCO system, and changing
`num_classes` to 80 would not make it one.

## The run checked into this repository

The saved checkpoint trained for 3,000 updates on a fixed pool of 3,000
generated training scenes. Evaluation uses 500 newly generated canvases built
from the MNIST test split.

At the original confidence threshold of 0.25:

| metric | result |
| --- | ---: |
| mAP at IoU 0.5 | 0.8696 |
| mean AP over IoU 0.50:0.05:0.95 | 0.7011 |
| detections per scene | 2.54 |

The second number is COCO-style in the sense that it averages AP across the ten
IoU thresholds. It is **not** the official COCO evaluator: this code uses the
VOC all-points precision envelope and does not implement COCO area ranges,
max-detection settings, or its 101 recall samples.

The confidence cutoff is not neutral:

| confidence | detections / scene | mAP@0.5 | mean AP@.5:.95 |
| ---: | ---: | ---: | ---: |
| 0.10 | 2.880 | 0.8897 | 0.7136 |
| 0.25 | 2.540 | 0.8696 | 0.7011 |
| 0.40 | 2.348 | 0.8399 | 0.6816 |
| 0.60 | 2.012 | 0.7577 | 0.6232 |

Those numbers come from `threshold_sweep.py` and the saved checkpoint, not from
four retraining runs.

![ground truth and prediction](outputs/02_gt_vs_pred.png)

## Pipeline

1. `DigitSceneData` resizes and places one to four MNIST digits. Boxes are tight
   around the non-background pixels rather than the original 28x28 tile.
2. A small CNN produces a 16x16 feature map.
3. The cell containing a ground-truth centre becomes positive. If two centres
   land in the same cell, the smaller box wins.
4. Objectness uses focal BCE. Classification and `1 - CIoU` are evaluated only
   at positive cells.
5. At inference, objectness and the best class probability are multiplied,
   thresholded, and passed through per-class NMS.
6. Evaluation greedily matches predictions to unused ground truths in score
   order and integrates the precision envelope.

The assignment picture is the one I look at first when changing the data:

![target assignment](outputs/06_assignment.png)

## Where this setup cheats or loses information

- There is one feature scale and one prediction per cell. Crowded objects can
  collide before the loss sees them.
- In the original 3,000-scene pool, 20 of 7,499 objects share a cell with
  another object and are discarded by assignment.
- 1,212 of those scenes contain overlapping tight boxes. Digits are composited
  with pixelwise maximum, which is much cleaner than real occlusion.
- Background is always black and there are no distractor textures.
- The training pool is pre-generated and sampled with replacement. It is not an
  endless stream of new scenes.
- A single stride-8 map is forgiving for these object sizes and would be a poor
  choice across the scale range in COCO.
- The box decoder can predict outside the canvas. Evaluation naturally gives
  those boxes bad IoU; it does not clip them first.

`inspect_scenes.py` measures the collision and overlap assumptions for a chosen
seed instead of relying on the generator settings.

## Files I usually open

```
detector/data.py       scene generation and tight ink boxes
detector/target.py     the lossy one-cell assignment
detector/model.py      backbone, heads, and box decoding
detector/loss.py       focal/class/CIoU losses
detector/decode.py     thresholding and per-class NMS
detector/metrics.py    greedy matching and AP
experiments.py         original train/evaluate/plot run
inspect_scenes.py      data and assignment sanity checks
threshold_sweep.py     reevaluate the saved checkpoint
NOTES.md               run details and things I would change next
```

## Running it

I use Python 3.12 and CPU PyTorch:

```bash
pip install -r requirements.txt
pytest
python inspect_scenes.py
python threshold_sweep.py
python experiments.py          # retrains and overwrites the main outputs
```

MNIST downloads into `data/` on the first run. The saved checkpoint is ignored
by Git, while the figures and metric summaries are checked in.

## What I would add before trying real images

This is more than a dataset swap. At minimum I would want multi-scale features,
a less brittle assignment rule, augmentation, image normalization appropriate
to the backbone, crowd/ignore handling, batched evaluation, and comparison
against the official dataset evaluator. I would also stop generating every
training sample up front.

## References

- Redmon et al., *You Only Look Once* (2016)
- Lin et al., *Focal Loss for Dense Object Detection* (2017)
- Tian et al., *FCOS* (2019)
- Zheng et al., *Distance-IoU Loss* (2020)
