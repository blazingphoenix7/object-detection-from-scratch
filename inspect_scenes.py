"""Quick checks for the generated data that did not belong in the test suite.

The detector can only assign one object to each stride-8 cell. This script tells
me how often the scene generator violates that assumption. It also prints the
actual object-count distribution; asking for up to four digits does not mean all
four placements always succeed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from detector import DataConfig, DigitSceneData, box_iou


def inspect(data: DigitSceneData) -> dict[str, object]:
    stride = data.cfg.stride
    counts: Counter[int] = Counter()
    shared_cell_scenes = 0
    objects_lost_to_collision = 0
    overlapping_scenes = 0
    worst_iou = 0.0

    for boxes, _ in data.targets:
        counts[int(boxes.shape[0])] += 1
        if boxes.shape[0] < 2:
            continue

        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        cells = {(int(y / stride), int(x / stride)) for x, y in zip(cx, cy, strict=True)}
        lost = int(boxes.shape[0]) - len(cells)
        if lost:
            shared_cell_scenes += 1
            objects_lost_to_collision += lost

        pairwise = box_iou(boxes, boxes)
        pairwise.fill_diagonal_(0)
        scene_max = float(pairwise.max())
        if scene_max > 0:
            overlapping_scenes += 1
            worst_iou = max(worst_iou, scene_max)

    n = len(data)
    total_objects = sum(k * v for k, v in counts.items())
    return {
        "scenes": n,
        "objects": total_objects,
        "objects_per_scene": {str(k): counts[k] for k in sorted(counts)},
        "mean_objects_per_scene": round(total_objects / n, 4),
        "scenes_with_shared_output_cell": shared_cell_scenes,
        "objects_lost_by_single_cell_assignment": objects_lost_to_collision,
        "scenes_with_overlapping_ink_boxes": overlapping_scenes,
        "largest_pairwise_iou": round(worst_iou, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    args = parser.parse_args()

    data = DigitSceneData(DataConfig(), n_scenes=args.scenes, split=args.split, seed=args.seed)
    print(json.dumps(inspect(data), indent=2))


if __name__ == "__main__":
    main()
