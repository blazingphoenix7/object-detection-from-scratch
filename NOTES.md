# Notes from the detector

## 2026-07-15 -- original run

The first version went into one commit after the end-to-end experiment worked.
That made for a tidy repository and a fairly useless history. The checkpoint
contains the model/data configs and weights, but not the package versions,
elapsed time, or Git revision.

Training used 3,000 pre-generated scenes from the MNIST training split and
sampled that pool with replacement for 3,000 optimizer steps. Validation used
500 scenes made from MNIST test digits with seed 999. The published metrics use
confidence 0.25 and per-class NMS at IoU 0.45.

The output called `mAP` is the mean of this repository's VOC-style AP over IoU
thresholds 0.50 through 0.95. I originally labelled it as COCO mAP. That was too
strong: the threshold average is the same broad idea, but the evaluator is not
pycocotools-compatible.

## 2026-07-22 -- assignment sanity check

`inspect_scenes.py --scenes 3000 --seed 0 --split train` on the original data
settings reported:

```
objects:                              7499
mean objects / scene:                 2.4997
scenes with a shared output cell:     20
objects lost to a shared cell:        20
scenes with overlapping ink boxes:   1212
largest pairwise box IoU:             0.3499
```

The 20 lost targets are not a scene-generator failure. Both objects exist in
the image and target list; `assign_targets` can only retain one of them. The
smaller-box rule decides which one survives.

I also renamed `max_center_overlap` to `max_box_iou`. The old name was simply
wrong: the generator compares full box IoU and never computes centre overlap.
`threshold_sweep.py` translates the old key when loading the July 15 checkpoint.

## 2026-07-22 -- confidence sweep

Reevaluated the saved weights on the same 500 validation scenes:

| conf | detections/scene | mAP@0.5 | mean AP@.5:.95 |
| ---: | ---: | ---: | ---: |
| 0.10 | 2.880 | 0.8897 | 0.7136 |
| 0.25 | 2.540 | 0.8696 | 0.7011 |
| 0.40 | 2.348 | 0.8399 | 0.6816 |
| 0.60 | 2.012 | 0.7577 | 0.6232 |

The low threshold wins on this clean dataset. There is almost no background
texture, so retaining extra boxes costs less than the recall lost at 0.4 or 0.6.
I would not assume 0.1 remains best after adding clutter.

## Bugs found while doing the sweep

- Empty detections were created with fresh CPU tensors. A model running
  elsewhere therefore returned outputs on mixed devices only for empty images.
- The AP matcher made its claimed-ground-truth mask on CPU as well.

Both now preserve the device of the tensors they are derived from. CPU results
are unchanged.

I also stopped generating the notebook from a Python script. It duplicated the
README, forced the notebook into the same structure as my other experiments,
and was more work to edit than the notebook itself. The rebuilt `.ipynb` is now
the source.

## Next experiments

- Render the 20 shared-cell scenes and decide whether to expand positives to a
  centre region or move to a dynamic assignment.
- Add textured backgrounds before making the backbone larger.
- Measure AP separately by digit size; the aggregate number hides scale errors.
- Record false positives by class. Ones and sevens look like the likely first
  confusion, but I have not measured that yet.
