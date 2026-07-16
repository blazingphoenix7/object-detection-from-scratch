import torch

from detector.config import ModelConfig
from detector.model import Detector, decode_boxes


def test_forward_shapes():
    model = Detector(ModelConfig())
    x = torch.randn(2, 1, 128, 128)
    preds = model(x)
    assert preds.obj.shape == (2, 1, 16, 16)  # stride 8
    assert preds.cls.shape == (2, 10, 16, 16)
    assert preds.box.shape == (2, 4, 16, 16)
    assert model.num_parameters > 0


def test_objectness_bias_is_negative_at_init():
    # a background-biased objectness prior stabilises early training
    model = Detector(ModelConfig())
    assert float(model.obj_head.bias.detach().mean()) < -1.0


def test_decode_produces_valid_boxes():
    box_raw = torch.randn(2, 4, 16, 16)
    boxes = decode_boxes(box_raw, stride=8)
    assert boxes.shape == (2, 16, 16, 4)
    assert (boxes[..., 2] >= boxes[..., 0]).all()
    assert (boxes[..., 3] >= boxes[..., 1]).all()


def test_decode_centres_land_in_their_cell():
    # with zero raw box output, each cell's centre sits at (j+0.5, i+0.5)*stride
    boxes = decode_boxes(torch.zeros(1, 4, 16, 16), stride=8)
    cx = (boxes[0, 5, 7, 0] + boxes[0, 5, 7, 2]) / 2
    cy = (boxes[0, 5, 7, 1] + boxes[0, 5, 7, 3]) / 2
    assert abs(float(cx) - (7 + 0.5) * 8) < 1e-4
    assert abs(float(cy) - (5 + 0.5) * 8) < 1e-4
