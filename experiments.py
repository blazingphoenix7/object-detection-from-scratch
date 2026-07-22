"""Train the detector, evaluate mAP, and render every figure into outputs/.

Run from the project root::

    python experiments.py

Trains on CPU (~15-20 minutes) and saves a checkpoint to outputs/checkpoints/
so the notebook can load it without retraining.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from detector import (
    COCO_THRESHOLDS,
    DataConfig,
    Detector,
    DigitSceneData,
    ModelConfig,
    TrainConfig,
    compute_map,
    detect,
    train,
    viz,
)

OUT = Path(__file__).parent / "outputs"
CKPT = OUT / "checkpoints"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def step_log(step: int, parts: dict[str, float]) -> None:
    body = " ".join(f"{k}={parts[k]:.3f}" for k in ("total", "obj", "cls", "box"))
    log(f"  step {step}: {body}")


def rich_indices(data: DigitSceneData, k: int, min_boxes: int = 2) -> list[int]:
    idx = [i for i in range(len(data)) if data.targets[i][0].shape[0] >= min_boxes]
    return idx[:k]


def evaluate(model: Detector, data: DigitSceneData, stride: int) -> tuple[list, list, dict]:
    images = torch.stack([data.images[i].float() / 255.0 for i in range(len(data))])
    preds: list = []
    for i in range(0, len(data), 64):
        preds.extend(detect(model, images[i : i + 64], stride, conf_threshold=0.25))
    targets = [data.targets[i] for i in range(len(data))]
    metrics = compute_map(preds, targets, num_classes=10, iou_thresholds=COCO_THRESHOLDS)
    return preds, targets, metrics


def main() -> None:
    OUT.mkdir(exist_ok=True)
    CKPT.mkdir(exist_ok=True)
    torch.manual_seed(0)

    dcfg, mcfg = DataConfig(), ModelConfig()
    log("generating scenes...")
    train_data = DigitSceneData(dcfg, n_scenes=3000, split="train", seed=0)
    val_data = DigitSceneData(dcfg, n_scenes=500, split="test", seed=999)

    model = Detector(mcfg)
    log(f"training detector ({model.num_parameters:,} params, 3000 steps)")
    t0 = time.time()
    res = train(model, train_data, TrainConfig(steps=3000), stride=dcfg.stride, on_log=step_log)
    log(f"trained in {time.time() - t0:.0f}s")
    torch.save(
        {"state": model.state_dict(), "model_cfg": asdict(mcfg), "data_cfg": asdict(dcfg)},
        CKPT / "detector.pt",
    )

    log("evaluating mAP on 500 val scenes...")
    preds, targets, metrics = evaluate(model, val_data, dcfg.stride)
    log(f"mAP@0.5 = {metrics['mAP@0.5']:.4f} | mAP@[.5:.95] = {metrics['mAP']:.4f}")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    run_details = [
        f"finished={time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        f"elapsed_seconds={time.time() - t0:.1f}",
        f"python={sys.version.split()[0]}",
        f"torch={torch.__version__}",
        f"data={json.dumps(asdict(dcfg), sort_keys=True)}",
        f"model={json.dumps(asdict(mcfg), sort_keys=True)}",
        f"training={json.dumps(asdict(TrainConfig(steps=3000)), sort_keys=True)}",
        "validation_scenes=500",
        "validation_seed=999",
        "confidence=0.25",
        "nms_iou=0.45",
    ]
    (OUT / "run_details.txt").write_text("\n".join(run_details) + "\n")

    log("rendering figures...")
    gal = rich_indices(val_data, 8)
    viz.detection_gallery(model, val_data, gal, dcfg.stride, OUT / "01_detections.png")
    viz.gt_vs_pred(model, val_data, gal[:5], dcfg.stride, OUT / "02_gt_vs_pred.png")
    viz.training_curves(res.history, OUT / "03_training_curves.png")
    viz.pr_curves(preds, targets, 10, OUT / "04_pr_curves.png")
    viz.ap_bars(metrics["AP@0.5_per_class"], float(metrics["mAP@0.5"]), OUT / "05_ap_per_class.png")
    viz.assignment_grid(val_data, gal[0], dcfg.stride, OUT / "06_assignment.png")
    log("ALL DONE")


if __name__ == "__main__":
    main()
