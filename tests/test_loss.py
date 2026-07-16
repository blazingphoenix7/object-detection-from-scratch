import torch

from detector.config import ModelConfig, TrainConfig
from detector.loss import detection_loss, focal_bce
from detector.model import Detector
from detector.target import assign_targets


def _batch():
    boxes = torch.tensor([[10.0, 10.0, 30.0, 30.0], [60.0, 60.0, 90.0, 90.0]])
    labels = torch.tensor([2, 5])
    return [(boxes, labels), (torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))]


def test_loss_is_finite_scalar_and_backprops():
    model = Detector(ModelConfig())
    x = torch.randn(2, 1, 128, 128)
    preds = model(x)
    at = assign_targets(_batch(), 16, 16, 8)
    loss, parts = detection_loss(preds, at, stride=8, cfg=TrainConfig())
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert all(v >= 0 for v in (parts["obj"], parts["cls"], parts["box"]))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_focal_downweights_easy_negatives():
    logits = torch.tensor([-6.0, 0.0])  # confident-negative, uncertain
    targets = torch.zeros(2)
    fl = focal_bce(logits, targets)
    assert fl[0] < fl[1]  # the easy (confident) negative contributes less


def test_loss_handles_all_background_batch():
    model = Detector(ModelConfig())
    preds = model(torch.randn(1, 1, 128, 128))
    at = assign_targets([(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))], 16, 16, 8)
    loss, parts = detection_loss(preds, at, 8, TrainConfig())
    assert torch.isfinite(loss)
    assert parts["cls"] == 0.0 and parts["box"] == 0.0
