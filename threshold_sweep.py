"""Recheck the saved detector at a few confidence cutoffs.

This is separate from experiments.py because retraining the model just to look
at an inference threshold is a waste of fifteen minutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from detector import (
    COCO_THRESHOLDS,
    DataConfig,
    Detector,
    DigitSceneData,
    ModelConfig,
    compute_map,
    detect,
)


def load_model(path: Path) -> tuple[Detector, DataConfig]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Detector(ModelConfig(**saved["model_cfg"]))
    model.load_state_dict(saved["state"])
    model.eval()

    data_cfg = dict(saved["data_cfg"])
    # Checkpoints from the first run used a bad name for this setting.
    if "max_center_overlap" in data_cfg:
        data_cfg["max_box_iou"] = data_cfg.pop("max_center_overlap")
    return model, DataConfig(**data_cfg)


def evaluate_threshold(model: Detector, data: DigitSceneData, threshold: float) -> dict[str, float]:
    images = torch.stack([image.float() / 255.0 for image in data.images])
    predictions = []
    for i in range(0, len(data), 64):
        predictions.extend(detect(model, images[i : i + 64], data.cfg.stride, conf_threshold=threshold))

    metrics = compute_map(predictions, data.targets, data.cfg.num_classes, COCO_THRESHOLDS)
    n_detections = sum(int(pred.boxes.shape[0]) for pred in predictions)
    map50 = metrics["mAP@0.5"]
    map_all = metrics["mAP"]
    assert isinstance(map50, float) and isinstance(map_all, float)
    return {
        "detections_per_scene": round(n_detections / len(data), 4),
        "mAP@0.5": round(map50, 4),
        "mAP@[.5:.95]": round(map_all, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/detector.pt"))
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--output", type=Path, default=Path("outputs/threshold_sweep.json"))
    args = parser.parse_args()

    model, cfg = load_model(args.checkpoint)
    data = DigitSceneData(cfg, n_scenes=args.scenes, split="test", seed=args.seed)
    results = {
        str(threshold): evaluate_threshold(model, data, threshold)
        for threshold in (0.1, 0.25, 0.4, 0.6)
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
