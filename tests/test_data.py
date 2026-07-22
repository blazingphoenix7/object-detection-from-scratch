import torch

from detector.boxes import box_iou
from detector.config import DataConfig
from detector.data import DigitSceneData

CFG = DataConfig()
DATA = DigitSceneData(CFG, n_scenes=30, split="test", seed=0)


def test_scene_shapes_and_dtype():
    for i in range(len(DATA)):
        img, boxes, labels = DATA.get(i)
        assert img.shape == (1, CFG.image_size, CFG.image_size)
        assert img.min() >= 0.0 and img.max() <= 1.0
        assert boxes.shape[0] == labels.shape[0]
        assert CFG.min_digits <= boxes.shape[0] <= CFG.max_digits


def test_boxes_valid_and_in_bounds():
    for i in range(len(DATA)):
        _, boxes, labels = DATA.get(i)
        if boxes.numel() == 0:
            continue
        assert (boxes[:, 2] > boxes[:, 0]).all() and (boxes[:, 3] > boxes[:, 1]).all()
        assert boxes.min() >= 0 and boxes.max() <= CFG.image_size
        assert int(labels.min()) >= 0 and int(labels.max()) <= 9


def test_scene_generator_respects_box_overlap_limit():
    for boxes, _ in DATA.targets:
        if boxes.shape[0] < 2:
            continue
        ious = box_iou(boxes, boxes)
        ious.fill_diagonal_(0)
        assert float(ious.max()) <= CFG.max_box_iou + 1e-6


def test_batch_shapes():
    imgs, targets = DATA.sample_batch(8, torch.Generator().manual_seed(1))
    assert imgs.shape == (8, 1, CFG.image_size, CFG.image_size)
    assert len(targets) == 8


def test_determinism():
    a = DigitSceneData(CFG, n_scenes=3, split="test", seed=7)
    b = DigitSceneData(CFG, n_scenes=3, split="test", seed=7)
    assert torch.equal(a.images[0], b.images[0])
