import torch

from detector.boxes import box_area, box_iou, complete_iou, nms, xywh_to_xyxy, xyxy_to_xywh


def test_xywh_xyxy_roundtrip():
    b = torch.tensor([[5.0, 6.0, 10.0, 20.0], [0.0, 0.0, 4.0, 4.0]])
    assert torch.allclose(xyxy_to_xywh(xywh_to_xyxy(b)), b, atol=1e-5)


def test_box_iou_known_values():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0], [20.0, 20.0, 30.0, 30.0]])
    iou = box_iou(a, b)[0]
    assert torch.allclose(iou, torch.tensor([1.0, 25 / 175, 0.0]), atol=1e-5)


def test_box_area():
    assert float(box_area(torch.tensor([[0.0, 0.0, 3.0, 4.0]]))) == 12.0


def test_complete_iou_bounds():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert abs(float(complete_iou(a, a)) - 1.0) < 1e-5
    far = torch.tensor([[100.0, 100.0, 110.0, 110.0]])
    assert float(complete_iou(a, far)) < 0  # disjoint boxes are penalised below zero


def test_nms_suppresses_overlaps():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, iou_threshold=0.5)
    assert keep.tolist() == [0, 2]  # box 1 heavily overlaps box 0 and is removed


def test_nms_empty():
    assert nms(torch.zeros(0, 4), torch.zeros(0), 0.5).numel() == 0
